"""Tests for the 2026-12-07 diagnostic / provenance additions (tokenizer artifacts, diversity, layer stats)."""
import torch

from src.evaluation.diversity import diversity
from src.text.tokenizer import BLANK, UNK, Tokenizer


def test_artifact_roundtrip_keeps_ids_verbatim(tmp_path):
    t = Tokenizer(["z", "a", " ", "क"], mode="codepoint")  # constructor order, not sorted
    p = tmp_path / "tok.json"
    t.save_artifact(p, name="cp_test", version=1, normalization="tn-v1")
    u = Tokenizer.load(p)
    assert u.itos == t.itos and u.version == 1 and u.name == "cp_test"
    assert u.encode("za क") == t.encode("za क")


def test_extend_is_append_only(tmp_path):
    t = Tokenizer(sorted(["b", "a", "c"]), mode="codepoint")
    t.name, t.version = "cp", 1
    old = list(t.itos)
    u = t.extend(["অ", "a", "ਕ", "অ"])          # existing "a" and the duplicate are ignored
    assert u.itos[:len(old)] == old              # no existing id moved
    assert u.itos[len(old):] == ["অ", "ਕ"]
    assert u.version == 2 and u.parent == "cp@v1"
    p = tmp_path / "v2.json"
    u.save_artifact(p, name="cp", version=2, parent="cp@v1")
    assert Tokenizer.load(p).itos == u.itos


def test_old_format_files_still_load(tmp_path):
    t = Tokenizer(["a", "b"], mode="codepoint")
    p = tmp_path / "old.json"
    t.save(p)                                   # original format (no "format" key)
    assert Tokenizer.load(p).itos == [BLANK, UNK, "a", "b"]


def test_tampered_artifact_is_rejected(tmp_path):
    import json
    t = Tokenizer(["a", "b"], mode="codepoint")
    p = tmp_path / "tok.json"
    t.save_artifact(p, name="x")
    d = json.loads(p.read_text(encoding="utf-8"))
    d["itos"] = d["itos"][:2] + ["b", "a"]      # reordered ids, hash unchanged
    p.write_text(json.dumps(d), encoding="utf-8")
    try:
        Tokenizer.load(p)
    except AssertionError:
        return
    raise AssertionError("reordered vocabulary was accepted")


def test_diversity_detects_collapse():
    hyps = ["so"] * 9 + ["hello"]
    ids = [[5]] * 9 + [[2, 3, 4]]
    langs = ["hi"] * 5 + ["en"] * 5
    d = diversity(hyps, ids, langs)
    o = d["overall"]
    assert o["unique_transcripts"] == 2 and o["most_frequent_transcript"] == "so"
    assert o["most_frequent_transcript_pct"] == 90.0 and o["one_token_pct"] == 90.0
    assert o["empty_pct"] == 0.0 and o["most_frequent_token"] == 5
    assert d["per_language"]["hi"]["unique_transcripts"] == 1


def test_layer_stats_shapes_and_no_param_change():
    import numpy as np
    from src.audio.features import LogMel
    from src.evaluation.representation import layer_stats
    from src.models.hybrid_rnnt_ctc import HybridRNNTCTC

    class DS:
        items = [{"n": 16000 * s, "language": "x"} for s in (1, 2, 3)]

        def wav(self, i):
            return np.random.RandomState(i).randn(self.items[i]["n"]).astype(np.float32) * 0.1

    torch.manual_seed(0)
    m = HybridRNNTCTC(80, 20, d_model=32, heads=4, ff=64, layers=2, conv_kernel=3, sub_channels=32,
                      sub_stages=2, chunk=4, left_chunks=2, pred_dim=16, joint_dim=16)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    m.train()
    rng = torch.get_rng_state()
    s = layer_stats(m, LogMel(80), DS(), [0, 1, 2], "cpu")
    assert len(s["layers"]) == 3 and s["clips"] == 3 and m.training
    assert torch.equal(rng, torch.get_rng_state())              # no random numbers consumed
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
