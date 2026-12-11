"""Leakage/quality filter used when extending the training set on Kaggle (scripts/kaggle_extend_train.py)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kaggle_extend_train import filter_new  # noqa: E402


def _ex(i, **kw):
    e = {"id": f"x:{i}", "source": "hien_mucs", "language": "hi-en", "group": f"spk:{i}",
         "text": "a b c d e", "text_key": f"words {i} here and there", "duration": 3.0,
         "rms_dbfs": -20.0, "audio_sha1": f"h{i}"}
    e.update(kw)
    return e


def test_filter_new_rules():
    held_text_key = "this sentence is in the test set exactly"
    rows = [
        _ex(0),                                             # kept
        _ex(1, group="spk:VAL"),                            # speaker in val/test
        _ex(2, audio_sha1="hTEST"),                         # audio in val/test
        _ex(3, text_key=held_text_key),                     # long transcript in val/test
        _ex(4, audio_sha1="hTRAIN"),                        # duplicate of existing train audio
        _ex(5, audio_sha1="h0"),                            # duplicate of a new clip kept above
        _ex(6, duration=0.2),                               # too short
        _ex(7, duration=25.0),                              # too long for training
        _ex(8, rms_dbfs=-70.0),                             # near silent
        _ex(9, text_key=""),                                # empty text
        _ex(10, text_key="one two", duration=19.0),         # 0.1 words/s: implausible rate
        _ex(11, decode_error="RuntimeError"),               # undecodable
    ]
    seen, rej = {"hTRAIN"}, Counter()
    kept = filter_new(rows, {"spk:VAL"}, {"hTEST"}, {held_text_key}, seen, rej)
    assert [e["id"] for e in kept] == ["x:0"]
    assert "h0" in seen
    assert rej == Counter({
        "hien_mucs|leak_group_in_val_or_test": 1, "hien_mucs|leak_audio_in_val_or_test": 1,
        "hien_mucs|leak_text_in_val_or_test": 1, "hien_mucs|duplicate_audio_in_train": 2,
        "hien_mucs|too_short": 1, "hien_mucs|too_long": 1, "hien_mucs|near_silent": 1,
        "hien_mucs|empty_text": 1, "hien_mucs|speaking_rate": 1, "hien_mucs|decode_error": 1})
