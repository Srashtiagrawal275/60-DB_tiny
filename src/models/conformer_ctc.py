"""Causal (chunk-streaming) Conformer + CTC acoustic model. Separate from the DS-CNN+GRU baseline.

    log-Mel (B,T,F) -> global CMVN -> 2 causal Conv1d, stride 2 each (4x, 40 ms frames)
    -> Linear to d_model -> N Conformer blocks -> LayerNorm -> Linear -> CTC

Conformer block (Gulati et al., 2020), made streaming-safe:
    x + 1/2 FFN -> x + chunked MHSA -> x + causal Conv module -> x + 1/2 FFN -> LayerNorm
  * Chunked attention: output frames are grouped into chunks of `chunk` frames (8 = 320 ms).
    A frame attends to every frame of its own chunk and to `left_chunks` previous chunks, never to
    later chunks. Training uses exactly this mask, so streaming output == offline output.
    Algorithmic latency = one chunk (plus feature window).
  * Relative position bias (learned, per head, per distance) instead of absolute positions, so
    arbitrarily long streams work.
  * Convolution module: depthwise conv is causal (left padding only, cached when streaming) and
    uses LayerNorm instead of BatchNorm (no batch statistics).
All weights are randomly initialized; no pretrained weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dscnn_gru import CausalConv1d, ChannelLayerNorm


class FeedForward(nn.Module):
    def __init__(self, d, ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(ff, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ChunkedSelfAttention(nn.Module):
    def __init__(self, d, heads, chunk, left_chunks, dropout):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.chunk, self.left = chunk, chunk * left_chunks
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        # relative distance i - j ranges over [-(chunk-1), left + chunk - 1]
        self.rel_bias = nn.Parameter(torch.zeros(heads, self.left + 2 * chunk))

    def _bias(self, q_pos, k_pos):
        d = q_pos[:, None] - k_pos[None, :]
        idx = (d + self.chunk - 1).clamp(0, self.rel_bias.size(1) - 1)
        return self.rel_bias[:, idx]                                     # (H, Tq, Tk)

    def _attend(self, xq, xkv, q_pos, k_pos, key_valid):
        B, Tq, D = xq.shape
        q = self.qkv(xq)[..., :D]
        kv = self.qkv(xkv)[..., D:]
        k, v = kv.split(D, dim=-1)
        q = q.view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = k.view(B, -1, self.h, self.dk).transpose(1, 2)
        v = v.view(B, -1, self.h, self.dk).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / self.dk ** 0.5 + self._bias(q_pos, k_pos)
        qc, kc = q_pos // self.chunk, k_pos // self.chunk
        allowed = (kc[None, :] <= qc[:, None]) & (k_pos[None, :] >= qc[:, None] * self.chunk - self.left)
        mask = allowed[None, None] & key_valid[:, None, None, :]           # (B,1,Tq,Tk)
        att = att.masked_fill(~mask, torch.finfo(att.dtype).min)
        att = self.drop(att.softmax(-1))
        out = (att @ v).transpose(1, 2).reshape(B, Tq, D)
        return self.proj(out)

    def forward(self, x, valid):
        """Offline: x (B,T,D), valid (B,T) bool."""
        xn = self.norm(x)
        pos = torch.arange(x.size(1), device=x.device)
        return self.drop(self._attend(xn, xn, pos, pos, valid))

    def forward_chunk(self, x, cache, offset):
        """Streaming: x = one chunk (B,C,D); cache = previous normalized inputs (B,<=left,D)."""
        xn = self.norm(x)
        kv = xn if cache is None else torch.cat([cache, xn], 1)
        q_pos = torch.arange(offset, offset + x.size(1), device=x.device)
        k_pos = torch.arange(offset + x.size(1) - kv.size(1), offset + x.size(1), device=x.device)
        valid = torch.ones(x.size(0), kv.size(1), dtype=torch.bool, device=x.device)
        out = self.drop(self._attend(xn, kv, q_pos, k_pos, valid))
        return out, kv[:, -self.left:] if self.left else kv[:, :0]


class ConvModule(nn.Module):
    def __init__(self, d, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = CausalConv1d(d, d, kernel, groups=d)
        self.dw_norm = ChannelLayerNorm(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid, cache=None):
        y = self.norm(x).masked_fill(~valid[..., None], 0.0).transpose(1, 2)   # (B,D,T)
        y = F.glu(self.pw1(y), dim=1)
        y, cache = self.dw(y, cache)
        y = self.pw2(F.silu(self.dw_norm(y)))
        return self.drop(y.transpose(1, 2)), cache


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, ff, kernel, chunk, left_chunks, dropout):
        super().__init__()
        self.ff1 = FeedForward(d, ff, dropout)
        self.att = ChunkedSelfAttention(d, heads, chunk, left_chunks, dropout)
        self.conv = ConvModule(d, kernel, dropout)
        self.ff2 = FeedForward(d, ff, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, valid):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x, valid)
        c, _ = self.conv(x, valid)
        x = x + c
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)

    def forward_chunk(self, x, state, offset):
        att_cache, conv_cache = state if state else (None, None)
        x = x + 0.5 * self.ff1(x)
        a, att_cache = self.att.forward_chunk(x, att_cache, offset)
        x = x + a
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        c, conv_cache = self.conv(x, valid, conv_cache)
        x = x + c
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x), (att_cache, conv_cache)


class ConformerCTC(nn.Module):
    def __init__(self, n_mels, vocab_size, d_model=144, heads=4, ff=576, layers=6, conv_kernel=15,
                 sub_channels=144, chunk=8, left_chunks=8, dropout=0.1):
        super().__init__()
        self.register_buffer("cmvn_mean", torch.zeros(n_mels))
        self.register_buffer("cmvn_std", torch.ones(n_mels))
        self.sub1 = CausalConv1d(n_mels, sub_channels, 3, stride=2)
        self.sub2 = CausalConv1d(sub_channels, sub_channels, 3, stride=2)
        self.sub_norm = ChannelLayerNorm(sub_channels)
        self.inp = nn.Linear(sub_channels, d_model)
        self.inp_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(ConformerBlock(d_model, heads, ff, conv_kernel, chunk, left_chunks, dropout)
                                    for _ in range(layers))
        self.out = nn.Linear(d_model, vocab_size)
        self.total_stride, self.chunk = 4, chunk

    # ---- helpers (same interface as DSCNNGRUCTC) -------------------------------------------------
    def set_cmvn(self, mean, std):
        self.cmvn_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.cmvn_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-5))

    def output_lengths(self, feat_lens):
        L = feat_lens.clone()
        for _ in range(2):
            L = torch.where(L > 0, torch.div(L - 1, 2, rounding_mode="floor") + 1, torch.zeros_like(L))
        return L

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _subsample(self, feats, caches=None):
        x = ((feats - self.cmvn_mean) / self.cmvn_std).transpose(1, 2)
        c1, c2 = caches if caches else (None, None)
        x, c1 = self.sub1(x, c1)
        x, c2 = self.sub2(torch.relu(x), c2)
        x = torch.relu(self.sub_norm(x)).transpose(1, 2)
        return self.inp_drop(self.inp(x)), (c1, c2)

    # ---- offline ---------------------------------------------------------------------------------
    def forward(self, feats, feat_lens):
        """feats (B,T,F), feat_lens (B,) -> logits (B,T',V), out_lens (B,)."""
        x, _ = self._subsample(feats)
        out_lens = self.output_lengths(feat_lens)
        valid = torch.arange(x.size(1), device=x.device)[None, :] < out_lens[:, None]
        for b in self.blocks:
            x = b(x, valid)
        return self.out(x), out_lens

    # ---- streaming -------------------------------------------------------------------------------
    @torch.no_grad()
    def forward_chunk(self, feats_chunk, state=None):
        """One chunk of features (B, chunk*4 frames, F) -> logits (B, chunk, V), new state."""
        assert feats_chunk.size(1) == self.chunk * self.total_stride, "feed exactly one chunk"
        st = state or {"sub": None, "blocks": [None] * len(self.blocks), "offset": 0}
        x, sub = self._subsample(feats_chunk, st["sub"])
        blocks = []
        for b, s in zip(self.blocks, st["blocks"]):
            x, s = b.forward_chunk(x, s, st["offset"])
            blocks.append(s)
        return self.out(x), {"sub": sub, "blocks": blocks, "offset": st["offset"] + x.size(1)}
