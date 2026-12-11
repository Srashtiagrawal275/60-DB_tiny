"""Phase 3 unit tests: tokenizer, features, model/CTC lengths, decoding, streaming == offline."""
import numpy as np
import pytest
import torch

from src.audio.features import LogMel, mel_filterbank
from src.decoding.ctc import greedy_ids
from src.models.dscnn_gru import DSCNNGRUCTC
from src.text.normalize import normalize_for_asr
from src.text.tokenizer import Tokenizer, split_units

# ---------------- tokenizer ----------------


def test_clusters_keep_marks_with_base():
    units = split_units("क्या हिंदी")
    assert "".join(units) == "क्या हिंदी"
    for u in units:  # no unit may start with a combining mark
        import unicodedata
        assert not unicodedata.category(u[0]).startswith("M")
    assert units[:2] == ["क्", "या"]


def test_codepoint_mode():
    assert split_units("कि", "codepoint") == ["क", "ि"]


@pytest.mark.parametrize("text", ["इस tutorial में हम सीखेंगे", "hello world", "प्रशिक्षण ज़रूर हूँ"])
def test_tokenizer_roundtrip(text):
    tok = Tokenizer.build([text])
    assert tok.decode(tok.encode(text)) == text
    assert tok.blank_id == 0 and 0 not in tok.encode(text)


def test_unknown_maps_to_unk():
    tok = Tokenizer.build(["abc"])
    assert tok.encode("abz") == [tok.stoi["a"], tok.stoi["b"], tok.unk_id]


def test_tokenizer_save_load(tmp_path):
    tok = Tokenizer.build(["नमस्ते world"])
    tok.save(tmp_path / "t.json")
    tok2 = Tokenizer.load(tmp_path / "t.json")
    assert tok2.itos == tok.itos and tok2.mode == tok.mode


def test_normalize_for_asr():
    assert normalize_for_asr("Hello, World!  नमस्ते।") == "hello world नमस्ते"

# ---------------- features ----------------


def test_mel_filterbank_no_empty_filters():
    for n in (40, 80):
        fb = mel_filterbank(n, 512, 16000)
        assert fb.shape == (n, 257) and (fb.sum(1) > 0).all()


def test_logmel_frame_count_and_causality():
    fe = LogMel(80)
    assert fe.num_frames(16000) == 98  # (16000-400)//160 + 1
    wav = torch.randn(1, 16000)
    f1 = fe(wav)
    assert f1.shape == (1, 98, 80)
    wav2 = wav.clone()
    wav2[0, 8000:] = 0  # changing the future must not change early frames
    f2 = fe(wav2)
    early = (8000 - 400) // 160 + 1
    assert torch.allclose(f1[:, :early], f2[:, :early])

# ---------------- model / CTC ----------------


def _model(**kw):
    torch.manual_seed(0)
    m = DSCNNGRUCTC(n_mels=80, vocab_size=30, channels=32, n_blocks=2, kernel=5,
                    gru_hidden=48, gru_layers=2, dropout=0.0, **kw)
    return m.eval()


def test_output_lengths_match_logits():
    m = _model()
    for T in (1, 2, 3, 4, 5, 97, 100, 101):
        logits, lens = m(torch.randn(1, T, 80), torch.tensor([T]))
        assert logits.size(1) == int(lens[0]) == (T + 3) // 4


def test_padding_does_not_change_valid_outputs():
    m = _model()
    x = torch.randn(1, 50, 80)
    a, la = m(x, torch.tensor([50]))
    xp = torch.cat([x, torch.randn(1, 30, 80)], 1)
    b, _ = m(xp, torch.tensor([50]))
    assert torch.allclose(a[:, : int(la[0])], b[:, : int(la[0])], atol=1e-5)


def test_ctc_loss_finite_and_backward():
    m = _model().train()
    feats = torch.randn(2, 120, 80)
    lens = torch.tensor([120, 80])
    logits, out_lens = m(feats, lens)
    targets = torch.randint(1, 30, (2, 10))
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        logits.log_softmax(-1).transpose(0, 1), targets, out_lens, torch.tensor([10, 6]))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize("chunk", [4, 16, 32, 64])
def test_streaming_equals_offline(chunk):
    m = _model()
    x = torch.randn(1, 128, 80)
    off, _ = m(x, torch.tensor([128]))
    state, outs = None, []
    for s in range(0, 128, chunk):
        y, state = m.forward_chunk(x[:, s:s + chunk], state)
        outs.append(y)
    assert torch.allclose(off, torch.cat(outs, 1), atol=1e-4)


def test_random_init_not_pretrained():
    a, b = _model(), DSCNNGRUCTC(80, 30, 32, 2, 5, 48, 2, 0.0)
    assert not torch.allclose(a.out.weight, b.out.weight)

# ---------------- decoding ----------------


def test_greedy_collapse_and_blank():
    V = 5
    seq = [0, 1, 1, 0, 1, 2, 2, 0, 0, 3, 3]
    logits = torch.full((1, len(seq), V), -10.0)
    for t, s in enumerate(seq):
        logits[0, t, s] = 0
    assert greedy_ids(logits, torch.tensor([len(seq)]))[0] == [1, 1, 2, 3]
    assert greedy_ids(logits, torch.tensor([3]))[0] == [1]
