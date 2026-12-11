"""Tests for the streaming hybrid RNN-T + CTC model (src/models/hybrid_rnnt_ctc.py) and the
SentencePiece tokenizer (src/text/tokenizer.py, SPTokenizer)."""
import pytest
import torch

from src.models.hybrid_rnnt_ctc import HybridRNNTCTC

CHUNK, LEFT, V = 4, 2, 40


def _model(**kw):
    torch.manual_seed(0)
    args = dict(d_model=32, heads=4, ff=64, layers=2, conv_kernel=5, sub_channels=24, sub_stages=3,
                chunk=CHUNK, left_chunks=LEFT, dropout=0.0, pred_dim=24, joint_dim=24)
    args.update(kw)
    return HybridRNNTCTC(80, V, **args).eval()


def test_8x_output_lengths_match():
    m = _model()
    for T in (1, 7, 8, 9, 100, 123):
        logits, lens = m(torch.randn(1, T, 80), torch.tensor([T]))
        assert logits.size(1) == int(lens[0]) == (T + 7) // 8


def test_padding_does_not_change_valid_outputs():
    m = _model()
    x = torch.randn(1, 96, 80)
    a, la = m.encode(x, torch.tensor([96]))
    b, _ = m.encode(torch.cat([x, torch.randn(1, 40, 80)], 1), torch.tensor([96]))
    n = int(la[0])
    assert torch.allclose(a[:, :n], b[:, :n], atol=1e-5)


def test_no_lookahead_beyond_chunk():
    m = _model()
    x = torch.randn(1, 256, 80)                       # 32 encoder frames = 8 chunks of 4
    a, _ = m.encode(x, torch.tensor([256]))
    x2 = x.clone()
    x2[:, 128:] = torch.randn(1, 128, 80)             # change from encoder frame 16 (chunk 4) on
    b, _ = m.encode(x2, torch.tensor([256]))
    assert torch.allclose(a[:, :16], b[:, :16], atol=1e-5)
    assert not torch.allclose(a[:, 16:], b[:, 16:], atol=1e-3)


@pytest.mark.parametrize("n_chunks", [1, 3, 7])
def test_streaming_encoder_equals_offline(n_chunks):
    m = _model()
    step = CHUNK * 8
    T = n_chunks * step
    x = torch.randn(2, T, 80)
    off, _ = m.encode(x, torch.tensor([T, T]))
    state, outs = None, []
    for s in range(0, T, step):
        y, state = m.forward_chunk(x[:, s:s + step], state)
        outs.append(y)
    assert torch.allclose(off, torch.cat(outs, 1), atol=1e-4)


def test_streaming_rnnt_equals_offline_greedy():
    m = _model()
    step = CHUNK * 8
    T = 6 * step
    x = torch.randn(2, T, 80)
    off = m.greedy_rnnt(x, torch.tensor([T, T]))
    state = None
    for s in range(0, T, step):
        hyps, state = m.stream_rnnt(x[:, s:s + step], state)
    assert hyps == off
    assert any(len(h) for h in off)                  # random weights emit something; test is not vacuous


def test_greedy_rnnt_respects_lengths():
    """A short utterance padded inside a batch decodes exactly as when it is alone."""
    m = _model()
    x = torch.randn(2, 160, 80)
    both = m.greedy_rnnt(x, torch.tensor([160, 72]))
    alone = m.greedy_rnnt(x[1:, :72], torch.tensor([72]))
    assert both[1] == alone[0]


@pytest.mark.parametrize("weights", [(0.7, 0.3), (0.0, 1.0), (1.0, 0.0)])
def test_hybrid_loss_finite_and_backward(weights):
    m = _model().train()
    feats, lens = torch.randn(2, 160, 80), torch.tensor([160, 100])
    tl = torch.tensor([6, 4])
    tg = torch.randint(1, V, (int(tl.sum()),))
    parts = m.loss(feats, lens, tg, tl, *weights)
    assert torch.isfinite(parts["total"])
    assert ("rnnt" in parts) == (weights[0] > 0) and ("ctc" in parts) == (weights[1] > 0)
    parts["total"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    rnnt_head_grad = m.joint_out.weight.grad
    assert (rnnt_head_grad is not None) == (weights[0] > 0)


def test_rnnt_loss_learns_tiny_example():
    """Overfit one utterance: the loss must drop and greedy RNN-T decoding must recover the target.
    Early in training RNN-T spreads a label's probability over many frames (no single frame prefers
    it), so greedy decoding lags the loss; we therefore train until it decodes, with a step limit."""
    m = _model(dropout=0.0).train()
    torch.manual_seed(1)
    feats, lens = torch.randn(1, 160, 80), torch.tensor([160])
    target = torch.tensor([5, 9, 3, 17, 5])
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first, decoded_at = None, None
    for step in range(1, 1501):
        loss = m.loss(feats, lens, target, torch.tensor([5]), 0.7, 0.3)["total"]
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            m.eval()
            if m.greedy_rnnt(feats, lens)[0] == target.tolist():
                decoded_at = step
                break
            m.train()
    assert loss.item() < 0.1 * first
    assert decoded_at is not None, "greedy RNN-T never recovered the training target"


def test_preset_sizes():
    import yaml
    cfg = yaml.safe_load(open("configs/model_hybrid.yaml", encoding="utf-8"))
    m = HybridRNNTCTC(80, 2048, **cfg["presets"]["h_v1"])
    n = m.num_params()
    assert 20e6 < n < 23e6                            # ~21-22 MB as INT8 on the phone (owner target ~20 MB)
    br = m.param_breakdown()
    assert sum(br.values()) == n and br["rnnt_head"] < 3e6


def test_sp_tokenizer_roundtrip(tmp_path):
    from src.text.tokenizer import SPTokenizer, Tokenizer
    texts = ["मुझे कल meeting के लिए reminder set करना है", "the lecture is about linux",
             "आज मौसम अच्छा है", "please open the file", "क्या आप ठीक हैं"] * 40
    tok = SPTokenizer.build(texts, tmp_path / "tokenizer.model", vocab_size=50)
    assert len(tok) == 50 and tok.blank_id == 0 and tok.unk_id == 1
    for t in texts[:5]:
        ids = tok.encode(t)
        assert 0 not in ids and tok.decode(ids) == t
    tok.save(tmp_path / "tokenizer.json")
    again = Tokenizer.load(tmp_path / "tokenizer.json")
    assert again.encode(texts[0]) == tok.encode(texts[0])


# ---- V2 front-end flags (2026-12-11): LayerNorm after each subsampling conv, float32 front-end ----------------
@pytest.mark.parametrize("n_chunks", [1, 3, 7])
def test_v2_frontend_streaming_equals_offline(n_chunks):
    m = _model(sub_norm_each=True, sub_fp32=True)
    step = CHUNK * 8
    T = n_chunks * step
    x = torch.randn(2, T, 80)
    off, _ = m.encode(x, torch.tensor([T, T]))
    state, outs = None, []
    for s in range(0, T, step):
        y, state = m.forward_chunk(x[:, s:s + step], state)
        outs.append(y)
    assert torch.allclose(off, torch.cat(outs, 1), atol=1e-4)


def test_v2_frontend_padding_and_lookahead():
    m = _model(sub_norm_each=True)
    x = torch.randn(1, 256, 80)
    a, la = m.encode(x, torch.tensor([256]))
    b, _ = m.encode(torch.cat([x, torch.randn(1, 40, 80)], 1), torch.tensor([256]))
    assert torch.allclose(a, b[:, :int(la[0])], atol=1e-5)
    x2 = x.clone()
    x2[:, 128:] = torch.randn(1, 128, 80)
    c, _ = m.encode(x2, torch.tensor([256]))
    assert torch.allclose(a[:, :16], c[:, :16], atol=1e-5)


def test_v2_flags_off_keep_state_dict_keys():
    old = set(_model().state_dict())
    assert old == set(_model(sub_norm_each=False, sub_fp32=False).state_dict())
    new = set(_model(sub_norm_each=True).state_dict())
    assert new - old == {f"sub_norms.{i}.ln.{w}" for i in range(2) for w in ("weight", "bias")}
