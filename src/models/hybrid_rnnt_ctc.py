"""Streaming hybrid RNN-T + CTC model (V1 trilingual model: Hindi, English, Hinglish).

Shared encoder, two output heads (the design of NVIDIA's Hybrid FastConformer):

    log-Mel (B,T,F) -> global CMVN -> `sub_stages` causal Conv1d, stride 2 each
                       (3 stages = 8x, 80 ms encoder frames)
    -> Linear to d_model -> N chunk-streaming Conformer blocks   (shared encoder)
        |-> CTC head:   Linear(d_model -> V)                      (helper loss + fast fallback)
        |-> RNN-T head: predictor (Embedding + LSTM over previous tokens)
                        joint     (Linear(enc) + Linear(pred) -> tanh -> Linear -> V)

The Conformer blocks are the ones from src/models/conformer_ctc.py (chunked causal attention,
causal conv module, LayerNorm only), so streaming output equals offline output exactly.
Token id 0 is both the CTC blank and the RNN-T blank; the predictor starts from it.
All weights are randomly initialized; no pretrained weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.conformer_ctc import ConformerBlock
from src.models.dscnn_gru import CausalConv1d, ChannelLayerNorm

BLANK = 0


class HybridRNNTCTC(nn.Module):
    def __init__(self, n_mels, vocab_size, d_model=256, heads=4, ff=1024, layers=12, conv_kernel=9,
                 sub_channels=256, sub_stages=3, chunk=4, left_chunks=8, dropout=0.1,
                 pred_dim=320, pred_layers=1, joint_dim=320, sub_norm_each=False, sub_fp32=False):
        super().__init__()
        self.register_buffer("cmvn_mean", torch.zeros(n_mels))
        self.register_buffer("cmvn_std", torch.ones(n_mels))
        self.subs = nn.ModuleList(CausalConv1d(n_mels if i == 0 else sub_channels, sub_channels, 3, stride=2)
                                  for i in range(sub_stages))
        self.sub_norm = ChannelLayerNorm(sub_channels)
        # V2 (2026-12-11, opt-in; both False = the original front-end, so old checkpoints load unchanged):
        # sub_norm_each: LayerNorm after every subsampling conv except the last (which already has sub_norm), so
        #   the conv outputs cannot drift in scale (E6's gradient spikes started in this front-end).
        # sub_fp32: run CMVN + subsampling in float32 even under AMP (fp16 overflow / precision in the front-end).
        self.sub_norms = nn.ModuleList(ChannelLayerNorm(sub_channels) for _ in range(sub_stages - 1)) \
            if sub_norm_each else None
        self.sub_fp32 = sub_fp32
        self.inp = nn.Linear(sub_channels, d_model)
        self.inp_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(ConformerBlock(d_model, heads, ff, conv_kernel, chunk, left_chunks, dropout)
                                    for _ in range(layers))
        self.out = nn.Linear(d_model, vocab_size)            # CTC head (named like ConformerCTC.out)
        # RNN-T head
        self.embed = nn.Embedding(vocab_size, pred_dim)
        self.pred_drop = nn.Dropout(dropout)
        self.pred = nn.LSTM(pred_dim, pred_dim, pred_layers, batch_first=True,
                            dropout=dropout if pred_layers > 1 else 0.0)
        self.joint_enc = nn.Linear(d_model, joint_dim)
        self.joint_pred = nn.Linear(pred_dim, joint_dim)
        self.joint_out = nn.Linear(joint_dim, vocab_size)
        self.vocab_size = vocab_size
        self.sub_stages, self.chunk = sub_stages, chunk
        self.total_stride = 2 ** sub_stages

    # ---- helpers (same interface as ConformerCTC) ------------------------------------------------
    def set_cmvn(self, mean, std):
        self.cmvn_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.cmvn_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-5))

    def output_lengths(self, feat_lens):
        L = feat_lens.clone()
        for _ in range(self.sub_stages):
            L = torch.where(L > 0, torch.div(L - 1, 2, rounding_mode="floor") + 1, torch.zeros_like(L))
        return L

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self):
        rnnt = [self.embed, self.pred, self.joint_enc, self.joint_pred, self.joint_out]
        n_rnnt = sum(p.numel() for m in rnnt for p in m.parameters())
        n_ctc = sum(p.numel() for p in self.out.parameters())
        return {"encoder": self.num_params() - n_rnnt - n_ctc, "ctc_head": n_ctc, "rnnt_head": n_rnnt}

    def _subsample(self, feats, caches=None):
        if self.sub_fp32 and feats.is_cuda and torch.is_autocast_enabled():
            with torch.autocast(device_type="cuda", enabled=False):
                x, new = self._subsample_core(feats.float(), caches)
        else:
            x, new = self._subsample_core(feats, caches)
        return self.inp_drop(self.inp(x)), new

    def _subsample_core(self, feats, caches):
        x = ((feats - self.cmvn_mean) / self.cmvn_std).transpose(1, 2)
        caches = caches or [None] * len(self.subs)
        new = []
        for i, (conv, c) in enumerate(zip(self.subs, caches)):
            if i:
                x = torch.relu(self.sub_norms[i - 1](x) if self.sub_norms is not None else x)
            x, c = conv(x, c)
            new.append(c)
        x = torch.relu(self.sub_norm(x)).transpose(1, 2)
        return x, new

    # ---- encoder ---------------------------------------------------------------------------------
    def encode(self, feats, feat_lens):
        """feats (B,T,F), feat_lens (B,) -> encoder output (B,T',D), out_lens (B,)."""
        x, _ = self._subsample(feats)
        out_lens = self.output_lengths(feat_lens)
        valid = torch.arange(x.size(1), device=x.device)[None, :] < out_lens[:, None]
        for b in self.blocks:
            x = b(x, valid)
        return x, out_lens

    def forward(self, feats, feat_lens):
        """CTC logits, so existing CTC code (evaluate, feasibility filter) works unchanged."""
        enc, out_lens = self.encode(feats, feat_lens)
        return self.out(enc), out_lens

    # ---- RNN-T pieces ----------------------------------------------------------------------------
    def predictor(self, tokens, state=None):
        """tokens (B,U) -> (B,U,P), new LSTM state."""
        y, state = self.pred(self.pred_drop(self.embed(tokens)), state)
        return y, state

    def joint(self, enc_proj, pred_proj):
        """Projected encoder (...,J) + projected predictor (...,J) -> fp32 logits (...,V).
        The last layer always runs in fp32 (also under autocast): the (B,T,U+1,V) logits feed the
        RNN-T loss, and keeping them fp32 avoids a second full-size copy."""
        h = torch.tanh(enc_proj + pred_proj)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return F.linear(h.float(), self.joint_out.weight, self.joint_out.bias)

    def loss(self, feats, feat_lens, targets, target_lens, rnnt_weight=0.7, ctc_weight=0.3):
        """targets: concatenated (sum L,) like src.data.packed.collate. Returns dict of losses,
        each summed over the batch and divided by the number of target tokens."""
        enc, out_lens = self.encode(feats, feat_lens)
        n_tok = target_lens.sum().clamp_min(1).float()
        res = {}
        total = 0.0
        if ctc_weight > 0:
            lp = self.out(enc).float().log_softmax(-1).transpose(0, 1)
            ctc = F.ctc_loss(lp, targets, out_lens, target_lens, blank=BLANK, reduction="sum",
                             zero_infinity=True) / n_tok
            res["ctc"] = ctc
            total = total + ctc_weight * ctc
        if rnnt_weight > 0:
            import torchaudio
            padded = torch.zeros(len(target_lens), int(target_lens.max()), dtype=torch.long, device=enc.device)
            for i, seg in enumerate(torch.split(targets, target_lens.tolist())):
                padded[i, :len(seg)] = seg
            pred, _ = self.predictor(F.pad(padded, (1, 0), value=BLANK))       # (B,U+1,P)
            logits = self.joint(self.joint_enc(enc).unsqueeze(2), self.joint_pred(pred).unsqueeze(1))
            rnnt = torchaudio.functional.rnnt_loss(logits, padded.int(), out_lens.int(), target_lens.int(),
                                                   blank=BLANK, reduction="sum") / n_tok
            res["rnnt"] = rnnt
            total = total + rnnt_weight * rnnt
        res["total"] = total
        return res

    # ---- RNN-T greedy decoding -------------------------------------------------------------------
    def init_decoder_state(self, batch, device):
        tok = torch.full((batch, 1), BLANK, dtype=torch.long, device=device)
        pred, hc = self.predictor(tok)
        return {"pred": self.joint_pred(pred[:, 0]), "hc": hc, "hyps": [[] for _ in range(batch)]}

    def _greedy_frames(self, enc, lens, st, max_symbols):
        """Run greedy RNN-T over encoder frames enc (B,T,D); frames t >= lens[b] are skipped."""
        ep = self.joint_enc(enc)
        B = enc.size(0)
        for t in range(enc.size(1)):
            active = t < lens
            for _ in range(max_symbols):
                k = self.joint(ep[:, t], st["pred"]).argmax(-1)
                emit = active & (k != BLANK)
                if not bool(emit.any()):
                    break
                p, hc = self.predictor(k[:, None], st["hc"])
                m = emit[:, None]
                st["pred"] = torch.where(m, self.joint_pred(p[:, 0]), st["pred"])
                st["hc"] = tuple(torch.where(m[None], new, old) for new, old in zip(hc, st["hc"]))
                for b in emit.nonzero().flatten().tolist():
                    st["hyps"][b].append(int(k[b]))
                active = emit
        return st

    @torch.no_grad()
    def greedy_rnnt(self, feats, feat_lens, max_symbols=5):
        """Offline greedy RNN-T decoding -> list of token-id lists."""
        enc, out_lens = self.encode(feats, feat_lens)
        st = self.init_decoder_state(enc.size(0), enc.device)
        return self._greedy_frames(enc, out_lens.to(enc.device), st, max_symbols)["hyps"]

    # ---- streaming -------------------------------------------------------------------------------
    @torch.no_grad()
    def forward_chunk(self, feats_chunk, state=None):
        """One chunk of features (B, chunk*total_stride frames, F) -> encoder out (B, chunk, D), state."""
        assert feats_chunk.size(1) == self.chunk * self.total_stride, "feed exactly one chunk"
        st = state or {"sub": None, "blocks": [None] * len(self.blocks), "offset": 0}
        x, sub = self._subsample(feats_chunk, st["sub"])
        blocks = []
        for b, s in zip(self.blocks, st["blocks"]):
            x, s = b.forward_chunk(x, s, st["offset"])
            blocks.append(s)
        return x, {"sub": sub, "blocks": blocks, "offset": st["offset"] + x.size(1)}

    @torch.no_grad()
    def stream_rnnt(self, feats_chunk, state=None, max_symbols=5):
        """Streaming greedy RNN-T: feed one feature chunk, get the token ids decoded so far."""
        state = state or {"enc": None, "dec": self.init_decoder_state(feats_chunk.size(0), feats_chunk.device)}
        enc, state["enc"] = self.forward_chunk(feats_chunk, state["enc"])
        lens = torch.full((enc.size(0),), enc.size(1), device=enc.device)
        state["dec"] = self._greedy_frames(enc, lens, state["dec"], max_symbols)
        return state["dec"]["hyps"], state
