"""Compact causal Zipformer2 transducer (RNN-T) with an auxiliary CTC head.

Isolated new architecture (arm C of the architecture comparison). Existing Conformer / GRU code
is not imported or changed. Encoder, subsampling, stateless predictor and joiner are icefall's
(vendored, Apache-2.0, see PATCHES.md); this file only wires them together with the same
interface as src/models/hybrid_rnnt_ctc.HybridRNNTCTC, so the existing data / feature /
evaluation code can drive it:

    log-Mel (B,T,80) @100 Hz -> global CMVN -> Conv2dSubsampling (T-7)//2 @50 Hz
    -> Zipformer2 (causal, chunk 16 frames @50 Hz = 320 ms, left context 128 frames = 2.56 s)
    -> output downsample x2 -> (B,T',D) @25 Hz (40 ms frames)
        |-> CTC head:   Dropout + Linear(D -> V)
        |-> RNN-T head: stateless predictor (Embedding + grouped Conv1d over the last
                        `context_size` tokens) and joiner (Linear+Linear -> tanh -> Linear)

Token id 0 is the CTC blank and the RNN-T blank. All weights random init; no pretrained weights.
The RNN-T loss is torchaudio's full (unpruned) loss: k2's pruned loss has no Windows build.
"""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import Decoder
from .joiner import Joiner
from .scaling import ScheduledFloat
from .subsampling import Conv2dSubsampling
from .zipformer import Zipformer2

BLANK = 0
EMBED_PAD = 7 + 2 * 3   # feature frames of right context needed by Conv2dSubsampling when streaming


def _tup(x, n):
    if isinstance(x, int):
        return (x,) * n
    x = tuple(int(v) for v in x)
    return x * n if len(x) == 1 else x


class Zipformer2Transducer(nn.Module):
    def __init__(self, n_mels, vocab_size,
                 downsampling_factor=(1, 2, 4, 8, 4, 2),
                 encoder_dim=(192, 256, 256, 256, 256, 192),
                 num_encoder_layers=(2, 2, 2, 2, 2, 2),
                 feedforward_dim=(512, 768, 768, 768, 768, 512),
                 num_heads=(4, 4, 4, 8, 4, 4),
                 encoder_unmasked_dim=(192, 192, 192, 192, 192, 192),
                 query_head_dim=32, pos_head_dim=4, value_head_dim=12, pos_dim=48,
                 cnn_module_kernel=(31, 31, 15, 15, 15, 31),
                 chunk_size=16, left_context_frames=128,
                 decoder_dim=320, joiner_dim=320, context_size=2,
                 ctc_dropout=0.1, causal=True, scheduled_dropout=True):
        super().__init__()
        n = len(downsampling_factor)
        self.register_buffer("cmvn_mean", torch.zeros(n_mels))
        self.register_buffer("cmvn_std", torch.ones(n_mels))
        enc_dims = _tup(encoder_dim, n)
        # icefall default schedule: dropout 0.3 -> 0.1 over 20k (adjusted) batches; 0 if not scheduled
        drop = (lambda: ScheduledFloat((0.0, 0.3), (20000.0, 0.1))) if scheduled_dropout else (lambda: 0.0)
        self.encoder_embed = Conv2dSubsampling(n_mels, enc_dims[0], dropout=drop())
        self.encoder = Zipformer2(
            output_downsampling_factor=2, downsampling_factor=tuple(downsampling_factor),
            encoder_dim=enc_dims, num_encoder_layers=_tup(num_encoder_layers, n),
            encoder_unmasked_dim=_tup(encoder_unmasked_dim, n), query_head_dim=_tup(query_head_dim, n),
            pos_head_dim=_tup(pos_head_dim, n), value_head_dim=_tup(value_head_dim, n), pos_dim=pos_dim,
            num_heads=_tup(num_heads, n), feedforward_dim=_tup(feedforward_dim, n),
            cnn_module_kernel=_tup(cnn_module_kernel, n), dropout=drop(), warmup_batches=4000.0,
            causal=causal, chunk_size=(chunk_size,) if causal else (-1,),
            left_context_frames=(left_context_frames,) if causal else (-1,))
        d = max(enc_dims)
        self.enc_dim = d
        self.ctc_out = nn.Sequential(nn.Dropout(ctc_dropout), nn.Linear(d, vocab_size))
        self.decoder = Decoder(vocab_size=vocab_size, decoder_dim=decoder_dim, blank_id=BLANK,
                               context_size=context_size)
        self.joiner = Joiner(encoder_dim=d, decoder_dim=decoder_dim, joiner_dim=joiner_dim,
                             vocab_size=vocab_size)
        self.vocab_size = vocab_size
        self.context_size = context_size
        self.chunk_size, self.left_context_frames = chunk_size, left_context_frames
        self.total_stride = 4
        self.batch_count = None  # not a ScheduledFloat; see set_batch_count

    # ---- bookkeeping (same names as HybridRNNTCTC) ----
    def set_cmvn(self, mean, std):
        self.cmvn_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.cmvn_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-5))

    def set_batch_count(self, batch_count: float):
        """Drives icefall's ScheduledFloat dropout / Balancer / Whiten schedules (icefall
        train.py set_batch_count). Must be called every update during training."""
        for name, m in self.named_modules():
            if hasattr(m, "batch_count"):
                m.batch_count = batch_count
            if hasattr(m, "name") and not isinstance(getattr(m, "name"), (nn.Module, torch.Tensor)):
                try:
                    m.name = name
                except AttributeError:
                    pass

    def output_lengths(self, feat_lens):
        L = torch.div(feat_lens - 7, 2, rounding_mode="floor")
        L = torch.div(L + 1, 2, rounding_mode="floor")
        return L.clamp_min(0)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self):
        g = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        return {"encoder_embed": g(self.encoder_embed), "encoder": g(self.encoder),
                "ctc_head": g(self.ctc_out), "predictor": g(self.decoder), "joiner": g(self.joiner)}

    # ---- encoder ----
    def _norm(self, feats):
        return (feats - self.cmvn_mean) / self.cmvn_std

    def encode(self, feats, feat_lens):
        """feats (B,T,F), feat_lens (B,) -> encoder output (B,T',D), out_lens (B,)."""
        if self.training or torch.jit.is_tracing() or torch.jit.is_scripting():
            return self._encode_dense(feats, feat_lens)
        # Padded right context can enter ConvNeXt before the attention mask,
        # and later downsampling groups also depend on the actual end frame.
        # Evaluate equal lengths together and pad only the *outputs*.
        groups = {}
        for i, length in enumerate(feat_lens.tolist()):
            groups.setdefault(length, []).append(i)
        if len(groups) == 1:
            return self._encode_dense(feats[:, :next(iter(groups))], feat_lens)
        outputs = [None] * feats.size(0)
        for length, indices in groups.items():
            idx = torch.tensor(indices, device=feats.device)
            block = feats[:, :length].index_select(0, idx)
            sizes = feat_lens.new_full((len(indices),), length)
            encoded, _ = self._encode_dense(block, sizes)
            for i, value in zip(indices, encoded.unbind(0)):
                outputs[i] = value
        return nn.utils.rnn.pad_sequence(outputs, batch_first=True), self.output_lengths(feat_lens)

    def _encode_dense(self, feats, feat_lens):
        x, x_lens = self.encoder_embed(self._norm(feats), feat_lens)
        mask = torch.arange(x.size(1), device=x.device)[None, :] >= x_lens[:, None]
        enc, out_lens = self.encoder(x.permute(1, 0, 2), x_lens, mask)
        enc = enc.permute(1, 0, 2)
        return enc, out_lens

    def forward(self, feats, feat_lens):
        """CTC logits, so existing CTC code (evaluate, feasibility filter) works unchanged."""
        enc, out_lens = self.encode(feats, feat_lens)
        return self.ctc_out(enc), out_lens

    # ---- losses ----
    def joint_logits(self, enc, dec):
        """enc (B,T,D), dec (B,U+1,Dd) -> fp32 (B,T,U+1,V) via the joiner (fp32 last layer)."""
        ep = self.joiner.encoder_proj(enc).unsqueeze(2)
        dp = self.joiner.decoder_proj(dec).unsqueeze(1)
        h = torch.tanh(ep + dp)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return F.linear(h.float(), self.joiner.output_linear.weight.float(),
                            self.joiner.output_linear.bias.float())

    def loss(self, feats, feat_lens, targets, target_lens, rnnt_weight=1.0, ctc_weight=0.3):
        """targets: concatenated (sum L,) like src.data.packed.collate. Each loss is summed over
        the batch and divided by the number of target tokens (as HybridRNNTCTC.loss)."""
        enc, out_lens = self.encode(feats, feat_lens)
        n_tok = target_lens.sum().clamp_min(1).float()
        res, total = {}, 0.0
        if ctc_weight > 0:
            lp = self.ctc_out(enc).float().log_softmax(-1).transpose(0, 1)
            ctc = F.ctc_loss(lp, targets, out_lens, target_lens, blank=BLANK, reduction="sum",
                             zero_infinity=True) / n_tok
            res["ctc"] = ctc
            total = total + ctc_weight * ctc
        if rnnt_weight > 0:
            import torchaudio
            padded = torch.zeros(len(target_lens), int(target_lens.max()), dtype=torch.long, device=enc.device)
            for i, seg in enumerate(torch.split(targets, target_lens.tolist())):
                padded[i, :len(seg)] = seg
            dec = self.decoder(F.pad(padded, (1, 0), value=BLANK))            # (B,U+1,Dd), left-padded
            logits = self.joint_logits(enc, dec)
            rnnt = torchaudio.functional.rnnt_loss(logits, padded.int(), out_lens.int(), target_lens.int(),
                                                   blank=BLANK, reduction="sum") / n_tok
            res["rnnt"] = rnnt
            total = total + rnnt_weight * rnnt
        res["total"] = total
        return res

    # ---- greedy RNN-T ----
    def _dec_step(self, ctx):
        """ctx (B,context_size) last tokens -> projected decoder output (B,J)."""
        return self.joiner.decoder_proj(self.decoder(ctx, need_pad=False)[:, 0])

    def init_decoder_state(self, batch, device):
        # same start context as training (Decoder left-pads with zero vectors, then the blank):
        # id -1 gives a zero embedding (icefall greedy_search convention)
        ctx = torch.full((batch, self.context_size), -1, dtype=torch.long, device=device)
        ctx[:, -1] = BLANK
        return {"ctx": ctx, "dproj": self._dec_step(ctx), "hyps": [[] for _ in range(batch)]}

    def _greedy_frames(self, enc, lens, st, max_symbols):
        ep = self.joiner.encoder_proj(enc)
        for t in range(enc.size(1)):
            active = t < lens
            for _ in range(max_symbols):
                logit = self.joiner.output_linear(torch.tanh(ep[:, t] + st["dproj"]))
                k = logit.argmax(-1)
                emit = active & (k != BLANK)
                if not bool(emit.any()):
                    break
                new_ctx = torch.cat([st["ctx"][:, 1:], k[:, None]], dim=1)
                st["ctx"] = torch.where(emit[:, None], new_ctx, st["ctx"])
                st["dproj"] = torch.where(emit[:, None], self._dec_step(st["ctx"]), st["dproj"])
                for b in emit.nonzero().flatten().tolist():
                    st["hyps"][b].append(int(k[b]))
                active = emit
        return st

    @torch.no_grad()
    def greedy_rnnt(self, feats, feat_lens, max_symbols=5):
        enc, out_lens = self.encode(feats, feat_lens)
        st = self.init_decoder_state(enc.size(0), enc.device)
        return self._greedy_frames(enc, out_lens.to(enc.device), st, max_symbols)["hyps"]

    # ---- streaming (icefall streaming_decode.py protocol) ----
    def stream_chunk_frames(self):
        """Feature frames (100 Hz) consumed per step, and the step advance."""
        return self.chunk_size * 2 + EMBED_PAD, self.chunk_size * 2

    def init_stream_state(self, batch, device):
        st = self.encoder.get_init_states(batch, device)
        st.append(self.encoder_embed.get_init_states(batch, device))
        st.append(torch.zeros(batch, dtype=torch.int32, device=device))
        return st

    @torch.no_grad()
    def forward_chunk(self, feats_chunk, states):
        """feats_chunk (B, chunk*2+13, F) -> encoder out (B, chunk/2, D), new states."""
        B, T, _ = feats_chunk.shape
        assert T == self.chunk_size * 2 + EMBED_PAD, (T, self.chunk_size)
        lens = torch.full((B,), T, dtype=torch.int64, device=feats_chunk.device)
        x, x_lens, new_embed = self.encoder_embed.streaming_forward(self._norm(feats_chunk), lens, states[-2])
        assert x.size(1) == self.chunk_size, (x.size(1), self.chunk_size)
        L = self.left_context_frames
        pad = torch.arange(x.size(1), device=x.device)[None, :] >= x_lens[:, None]
        processed = states[-1]
        pmask = (processed[:, None] <= torch.arange(L, device=x.device)[None, :]).flip(1)
        mask = torch.cat([pmask, pad], dim=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            enc, _, new_enc = self.encoder.streaming_forward(x.permute(1, 0, 2), x_lens, states[:-2], mask)
        return enc.permute(1, 0, 2), new_enc + [new_embed, processed + x_lens.to(processed.dtype)]

    @torch.no_grad()
    def stream_rnnt(self, feats_chunk, state=None, max_symbols=5):
        B, dev = feats_chunk.size(0), feats_chunk.device
        state = state or {"enc": self.init_stream_state(B, dev), "dec": self.init_decoder_state(B, dev)}
        enc, state["enc"] = self.forward_chunk(feats_chunk, state["enc"])
        lens = torch.full((B,), enc.size(1), device=dev)
        state["dec"] = self._greedy_frames(enc, lens, state["dec"], max_symbols)
        return state["dec"]["hyps"], state
