"""Unit tests for the isolated Zipformer2 transducer (src/models/zipformer2/). Random weights only."""
import math
import re
import warnings

import pytest
import torch
import torch.nn.functional as F

from src.models.zipformer2.asr_model import BLANK, EMBED_PAD, Zipformer2Transducer
from src.models.zipformer2.scaling import SwooshL, SwooshLForward, SwooshR, SwooshRForward

warnings.filterwarnings("ignore")

# the proposed compact preset (configs/model_zipformer2.yaml: zf2_c17)
CFG = dict(encoder_dim=(192, 224, 224, 224, 224, 192), num_encoder_layers=(2, 2, 2, 2, 2, 2),
           feedforward_dim=(448, 576, 640, 640, 576, 448), num_heads=(4, 4, 4, 8, 4, 4),
           decoder_dim=256, joiner_dim=256)
# a tiny variant for the slower tests (same code paths)
TINY = dict(encoder_dim=(64, 96, 96, 64), num_encoder_layers=(1, 1, 1, 1), feedforward_dim=(128, 192, 192, 128),
            num_heads=(4, 4, 4, 4), downsampling_factor=(1, 2, 4, 2), encoder_unmasked_dim=(64, 64, 64, 64),
            cnn_module_kernel=(15, 15, 7, 15), decoder_dim=64, joiner_dim=64)


def model(vocab=101, cfg=TINY, **kw):
    torch.manual_seed(0)
    return Zipformer2Transducer(80, vocab, **cfg, **kw)


def batch(lens, vocab, tok_lens, seed=1):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(len(lens), max(lens), 80, generator=g)
    tg = torch.randint(1, vocab, (sum(tok_lens),), generator=g)
    return feats, torch.tensor(lens), tg, torch.tensor(tok_lens)


def test_param_budget():
    for vocab, lo, hi in ((1024, 16.5e6, 17.5e6), (1536, 16.8e6, 17.8e6)):
        m = Zipformer2Transducer(80, vocab, **CFG)
        n = m.num_params()
        on_device = n - m.param_breakdown()["ctc_head"]
        assert lo <= n <= hi, n
        assert on_device * 1.0 / 2**20 < 20.0  # INT8 weights < 20 MiB before graph overhead


def test_swoosh_matches_formula_and_grad():
    x = torch.linspace(-20, 20, 2001, dtype=torch.float64).float().requires_grad_()
    for mod, ref, off, c in ((SwooshL(), SwooshLForward, 4.0, 0.035), (SwooshR(), SwooshRForward, 1.0, 0.313261687)):
        exact = torch.log1p(torch.exp(x.detach().double() - off)) - 0.08 * x.detach().double() - c
        assert torch.allclose(ref(x.detach()).double(), exact, atol=1e-5)
        y = mod(x)
        assert torch.allclose(y.double(), exact, atol=1e-5)
        (g,) = torch.autograd.grad(y.sum(), x)
        true = torch.sigmoid(x.detach() - off) - 0.08
        assert (g - true).abs().max() < 0.005  # icefall stores this derivative in 8 bits (by design)


def test_output_lengths_and_shapes():
    m = model().eval()
    lens = [600, 451, 120, 37]
    feats, fl, _, _ = batch(lens, 101, [3, 3, 3, 3])
    with torch.no_grad():
        enc, ol = m.encode(feats, fl)
        logits, ol2 = m(feats, fl)
    assert torch.equal(ol, m.output_lengths(fl)) and torch.equal(ol, ol2)
    assert enc.shape == (4, int(ol.max()), m.enc_dim)
    assert logits.shape == (4, int(ol.max()), 101)
    assert ol.tolist() == [((n - 7) // 2 + 1) // 2 for n in lens]


def test_padding_invariance():
    m = model().eval()
    feats, fl, _, _ = batch([500, 300], 101, [1, 1])
    with torch.no_grad():
        enc_b, ol = m.encode(feats, fl)
        enc_1, ol1 = m.encode(feats[1:2, :300], fl[1:2])
    n = int(ol1[0])
    torch.testing.assert_close(enc_b[1, :n], enc_1[0], atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_interleaved_lengths_ignore_arbitrary_padding():
    m = model().eval()
    lens = [75, 139, 75, 76]
    x, fl, _, _ = batch(lens, 101, [1] * len(lens))
    padded = F.pad(x, (0, 0, 0, 11), value=100.)
    y, sizes = m.encode(padded, fl)
    for i, n in enumerate(lens):
        ref, size = m.encode(x[i:i+1, :n], fl[i:i+1])
        assert sizes[i] == size[0]
        torch.testing.assert_close(y[i, :size[0]], ref[0], atol=1e-4, rtol=1e-4)
        assert not y[i, size[0]:].any()


def test_losses_finite_and_grads_reach_every_parameter():
    # batch_count None = schedules at their defaults: no stochastic layer / module skipping
    # (with a batch count, icefall skips whole layers at random early in training, by design,
    # so a skipped layer legitimately gets no gradient on that step)
    m = model().train()
    feats, fl, tg, tl = batch([400, 300, 250], 101, [20, 12, 9])
    parts = m.loss(feats, fl, tg, tl, rnnt_weight=1.0, ctc_weight=0.3)
    assert all(torch.isfinite(v) for v in parts.values())
    assert math.isclose(float(parts["total"]), float(parts["rnnt"] + 0.3 * parts["ctc"]), rel_tol=1e-5)
    parts["total"].backward()
    # Zipformer2EncoderLayer.bypass_scale is unused in the reference itself ("TODO: remove it");
    # the BypassModule scales (layers.N.bypass.bypass_scale, bypass_mid, out_combiner) are used
    dead = re.compile(r"layers\.\d+\.bypass_scale$")
    missing = [n for n, p in m.named_parameters() if p.grad is None and not dead.search(n)]
    assert all(m.get_parameter(n).grad is None for n, _ in m.named_parameters() if dead.search(n))
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not missing, missing
    assert not bad, bad


def test_ctc_infeasible_is_detectable():
    m = model()
    fl = torch.tensor([200])
    assert int(m.output_lengths(fl)[0]) == ((200 - 7) // 2 + 1) // 2  # caller drops clips with tokens > this


def test_blank_and_predictor_state():
    m = model(vocab=50).eval()
    assert BLANK == 0 and m.decoder.blank_id == 0
    y = torch.tensor([[5, 7, 9, 11]])
    with torch.no_grad():
        full = m.decoder(F.pad(y, (1, 0), value=BLANK))                 # training path, (1,5,D)
        st = m.init_decoder_state(1, "cpu")
        steps = [m.joiner.decoder_proj(m.decoder(st["ctx"], need_pad=False)[:, 0])]
        ctx = st["ctx"]
        for k in y[0]:
            ctx = torch.cat([ctx[:, 1:], k.view(1, 1)], 1)
            steps.append(m._dec_step(ctx))
    ref = m.joiner.decoder_proj(full[0])
    assert torch.allclose(torch.stack([s[0] for s in steps]), ref, atol=1e-5)
    assert torch.allclose(st["dproj"][0], ref[0], atol=1e-5)


def test_rnnt_loss_matches_bruteforce_tiny():
    """torchaudio RNN-T loss on our joint == explicit lattice forward algorithm."""
    m = model(vocab=6).eval()
    feats, fl, tg, tl = batch([80], 6, [3])
    with torch.no_grad():
        enc, ol = m.encode(feats, fl)
        dec = m.decoder(F.pad(tg[None], (1, 0), value=BLANK))
        lp = m.joint_logits(enc, dec).log_softmax(-1)[0]                # (T,U+1,V)
        T, U = int(ol[0]), 3
        alpha = torch.full((T, U + 1), -float("inf"))
        alpha[0, 0] = 0
        for t in range(T):
            for u in range(U + 1):
                if t == 0 and u == 0:
                    continue
                a = []
                if t > 0:
                    a.append(alpha[t - 1, u] + lp[t - 1, u, BLANK])
                if u > 0:
                    a.append(alpha[t, u - 1] + lp[t, u - 1, tg[u - 1]])
                alpha[t, u] = torch.logsumexp(torch.stack(a), 0)
        ref = -(alpha[T - 1, U] + lp[T - 1, U, BLANK])
        got = m.loss(feats, fl, tg, tl, rnnt_weight=1.0, ctc_weight=0.0)["rnnt"] * 3
    assert torch.allclose(got, ref, atol=1e-3), (got, ref)


@pytest.mark.parametrize("cfg", [TINY, CFG])
def test_streaming_equals_offline(cfg):
    m = model(cfg=cfg).eval()
    win, step = m.stream_chunk_frames()
    n_chunks = 14                      # 14 x 320 ms > 2.56 s: exercises left-context truncation
    T = step * n_chunks + EMBED_PAD
    x = torch.randn(1, T, 80, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        off, _ = m.encode(x, torch.tensor([T]))
        st, outs = m.init_stream_state(1, "cpu"), []
        for s in range(0, T - win + 1, step):
            o, st = m.forward_chunk(x[:, s:s + win], st)
            assert o.size(1) == m.chunk_size // 2
            outs.append(o)
        on = torch.cat(outs, 1)
    assert on.size(1) == n_chunks * m.chunk_size // 2
    assert torch.allclose(off[:, :on.size(1)], on, atol=1e-4), (off[:, :on.size(1)] - on).abs().max()


def test_streaming_greedy_equals_offline_greedy():
    m = model(vocab=30).eval()
    win, step = m.stream_chunk_frames()
    T = step * 10 + EMBED_PAD
    x = torch.randn(1, T, 80, generator=torch.Generator().manual_seed(4))
    n_out = 10 * m.chunk_size // 2
    with torch.no_grad():
        enc, _ = m.encode(x, torch.tensor([T]))
        st = m.init_decoder_state(1, "cpu")
        off = m._greedy_frames(enc[:, :n_out], torch.tensor([n_out]), st, 5)["hyps"][0]
        state = None
        for s in range(0, T - win + 1, step):
            hyp, state = m.stream_rnnt(x[:, s:s + win], state)
    assert hyp[0] == off and len(off) > 0


def test_chunk_boundary_causality():
    """Changing future input must not change outputs of already-finished chunks."""
    m = model().eval()
    win, step = m.stream_chunk_frames()
    T = step * 6 + EMBED_PAD
    x = torch.randn(1, T, 80)
    y = x.clone()
    cut = step * 3 + EMBED_PAD                  # first 3 chunks fully determined by x[:, :cut]
    y[:, cut:] = torch.randn_like(y[:, cut:])
    with torch.no_grad():
        a, _ = m.encode(x, torch.tensor([T]))
        b, _ = m.encode(y, torch.tensor([T]))
    k = 3 * m.chunk_size // 2
    assert torch.allclose(a[:, :k], b[:, :k], atol=1e-5)
    assert not torch.allclose(a[:, k:], b[:, k:], atol=1e-3)


def test_tiny_overfit_loss_decreases():
    m = model(vocab=20, scheduled_dropout=False).train()
    feats, fl, tg, tl = batch([300, 260], 20, [10, 8], seed=7)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    first = None
    for step in range(60):
        m.set_batch_count(float(step))
        loss = m.loss(feats, fl, tg, tl)["total"]
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss)
    assert float(loss) < 0.5 * first, (first, float(loss))
