"""Tests for the causal chunk-streaming Conformer + CTC (src/models/conformer_ctc.py)."""
import pytest
import torch

from src.models.conformer_ctc import ConformerCTC

CHUNK, LEFT = 4, 2  # small values so tests exercise chunk boundaries and the left-context limit


def _model(**kw):
    torch.manual_seed(0)
    args = dict(d_model=32, heads=4, ff=64, layers=2, conv_kernel=5, sub_channels=24,
                chunk=CHUNK, left_chunks=LEFT, dropout=0.0)
    args.update(kw)
    return ConformerCTC(80, 30, **args).eval()


def test_output_lengths_match_logits():
    m = _model()
    for T in (1, 2, 3, 4, 5, 97, 100, 101):
        logits, lens = m(torch.randn(1, T, 80), torch.tensor([T]))
        assert logits.size(1) == int(lens[0]) == (T + 3) // 4


def test_padding_does_not_change_valid_outputs():
    m = _model()
    x = torch.randn(1, 50, 80)
    a, la = m(x, torch.tensor([50]))
    b, _ = m(torch.cat([x, torch.randn(1, 30, 80)], 1), torch.tensor([50]))
    n = int(la[0])
    assert torch.allclose(a[:, :n], b[:, :n], atol=1e-5)


def test_no_lookahead_beyond_chunk():
    """Changing audio in a later chunk must not change outputs of earlier chunks."""
    m = _model()
    x = torch.randn(1, 128, 80)                       # 32 output frames = 8 chunks of 4
    a, _ = m(x, torch.tensor([128]))
    x2 = x.clone()
    x2[:, 64:] = torch.randn(1, 64, 80)               # change from output frame 16 (chunk 4) on
    b, _ = m(x2, torch.tensor([128]))
    assert torch.allclose(a[:, :16], b[:, :16], atol=1e-5)
    assert not torch.allclose(a[:, 16:], b[:, 16:], atol=1e-3)


def test_left_context_is_limited():
    """Audio older than the left-context window no longer influences attention (only through the
    causal conv, whose receptive field is short), so very old changes have small effect."""
    m = _model(conv_kernel=1, layers=1)               # isolate attention
    x = torch.randn(1, 128, 80)
    a, _ = m(x, torch.tensor([128]))
    x2 = x.clone()
    x2[:, :8] = torch.randn(1, 8, 80)                 # change output frames 0-1 (chunk 0)
    b, _ = m(x2, torch.tensor([128]))
    # chunk 4 (frames 16-19) attends to chunks 2-4 only -> unaffected by chunk 0
    assert torch.allclose(a[:, 16:20], b[:, 16:20], atol=1e-5)


@pytest.mark.parametrize("n_chunks", [1, 3, 9])
def test_streaming_equals_offline(n_chunks):
    m = _model()
    T = n_chunks * CHUNK * 4
    x = torch.randn(2, T, 80)
    off, _ = m(x, torch.tensor([T, T]))
    state, outs = None, []
    for s in range(0, T, CHUNK * 4):
        y, state = m.forward_chunk(x[:, s:s + CHUNK * 4], state)
        outs.append(y)
    assert torch.allclose(off, torch.cat(outs, 1), atol=1e-4)


def test_ctc_loss_finite_and_backward():
    m = _model().train()
    feats, lens = torch.randn(2, 120, 80), torch.tensor([120, 80])
    logits, out_lens = m(feats, lens)
    tg = torch.randint(1, 30, (2, 10))
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        logits.log_softmax(-1).transpose(0, 1), tg, out_lens, torch.tensor([10, 6]))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_preset_sizes():
    import yaml
    cfg = yaml.safe_load(open("configs/model_conformer.yaml", encoding="utf-8"))
    sizes = {k: ConformerCTC(80, 100, **v).num_params() for k, v in cfg["presets"].items()}
    assert sizes["c_xs"] < sizes["c_s"] < sizes["c_m"]
    assert sizes["c_m"] * 1 / 2**20 < 15  # int8 size under the 15 MB target
