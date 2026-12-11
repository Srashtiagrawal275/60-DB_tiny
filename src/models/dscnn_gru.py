"""Causal DS-CNN + unidirectional GRU + CTC acoustic model (spec section 7.1).

    log-Mel (B,T,F) -> global CMVN -> causal Conv1d stride 2 -> DS block stride 2  (4x, 40 ms)
    -> N causal depthwise-separable residual blocks -> GRU (unidirectional) -> Linear -> CTC

Every convolution is causal (left padding only). In streaming mode each conv keeps its
last (kernel-1) input frames as a cache and the GRU keeps its hidden state, so processing
audio chunk by chunk gives the same output as processing it all at once, provided each
chunk length (in feature frames) is a multiple of the total stride (4).
All weights use PyTorch's default random initialization: no pretrained weights.
"""
import torch
import torch.nn as nn


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels for (B, C, T) tensors. No batch statistics -> streaming-safe."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, kernel, stride=1, groups=1, bias=True):
        super().__init__()
        self.k, self.s = kernel, stride
        self.conv = nn.Conv1d(cin, cout, kernel, stride=stride, groups=groups, bias=bias)

    def forward(self, x, cache=None):
        if cache is None:  # offline / first chunk: zero left context
            cache = x.new_zeros(x.size(0), x.size(1), self.k - 1)
        xx = torch.cat([cache, x], dim=2)
        y = self.conv(xx)
        new_cache = xx[:, :, xx.size(2) - (self.k - 1):]
        return y, new_cache

    def out_len(self, n):
        return (n - 1) // self.s + 1 if n > 0 else 0


class DSBlock(nn.Module):
    def __init__(self, c, kernel, stride=1, dropout=0.0):
        super().__init__()
        self.dw = CausalConv1d(c, c, kernel, stride=stride, groups=c)
        self.n1 = ChannelLayerNorm(c)
        self.pw = nn.Conv1d(c, c, 1)
        self.n2 = ChannelLayerNorm(c)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.residual = stride == 1

    def forward(self, x, cache=None):
        y, cache = self.dw(x, cache)
        y = self.act(self.n1(y))
        y = self.drop(self.act(self.n2(self.pw(y))))
        return (y + x if self.residual else y), cache


class DSCNNGRUCTC(nn.Module):
    def __init__(self, n_mels, vocab_size, channels=96, n_blocks=4, kernel=5,
                 gru_hidden=192, gru_layers=2, dropout=0.1):
        super().__init__()
        self.register_buffer("cmvn_mean", torch.zeros(n_mels))
        self.register_buffer("cmvn_std", torch.ones(n_mels))
        self.in_conv = CausalConv1d(n_mels, channels, 3, stride=2)
        self.in_norm = ChannelLayerNorm(channels)
        self.sub2 = DSBlock(channels, 3, stride=2, dropout=dropout)
        self.blocks = nn.ModuleList(DSBlock(channels, kernel, 1, dropout) for _ in range(n_blocks))
        self.gru = nn.GRU(channels, gru_hidden, gru_layers, batch_first=True,
                          dropout=dropout if gru_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(gru_hidden, vocab_size)
        self.total_stride = 4

    # ---- helpers -------------------------------------------------------------------------
    def set_cmvn(self, mean, std):
        self.cmvn_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.cmvn_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-5))

    def output_lengths(self, feat_lens):
        L = feat_lens.clone()
        for conv in (self.in_conv, self.sub2.dw):
            L = torch.where(L > 0, torch.div(L - 1, conv.s, rounding_mode="floor") + 1,
                            torch.zeros_like(L))
        return L

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    # ---- forward ---------------------------------------------------------------------------
    def _encode(self, feats, state):
        caches = state["conv"] if state else [None] * (2 + len(self.blocks))
        new = []
        x = ((feats - self.cmvn_mean) / self.cmvn_std).transpose(1, 2)  # (B, F, T)
        x, c = self.in_conv(x, caches[0])
        new.append(c)
        x = torch.relu(self.in_norm(x))
        x, c = self.sub2(x, caches[1])
        new.append(c)
        for i, b in enumerate(self.blocks):
            x, c = b(x, caches[2 + i])
            new.append(c)
        x, h = self.gru(x.transpose(1, 2), state["gru"] if state else None)
        return self.out(self.drop(x)), {"conv": new, "gru": h}

    def forward(self, feats, feat_lens):
        """Offline: feats (B,T,F), lens (B,) -> logits (B,T',V), out_lens (B,)."""
        logits, _ = self._encode(feats, None)
        return logits, self.output_lengths(feat_lens)

    @torch.no_grad()
    def forward_chunk(self, feats_chunk, state=None):
        """Streaming: one chunk (B, T_chunk, F) with T_chunk % 4 == 0 -> logits, new state."""
        assert feats_chunk.size(1) % self.total_stride == 0, "chunk frames must be a multiple of 4"
        return self._encode(feats_chunk, state)
