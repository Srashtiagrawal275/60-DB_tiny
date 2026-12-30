"""Load the small development samples (training-split subsets) for Phase 3.

Reads <data_root>/dev_samples/<source>.parquet when pyarrow is available, otherwise the
exported copy <source>/index.jsonl + audio files (see scripts/phase3_export_dev_samples.py).
Both hold the same rows in the same order.
"""
import json
from pathlib import Path

from src.audio.features import decode_audio
from src.text.normalize import normalize_for_asr

try:
    import pyarrow.parquet as pq
except ImportError:  # interim env without pyarrow: use exported files
    pq = None

# source -> (language, audio column, text column)
SOURCES = {
    "hien_mucs": ("hi-en", "audio", "transcript"),
    "hi_shrutilipi": ("hi", "audio_filepath", "text"),
    "en_peoples_speech": ("en", "audio", "text"),
}


def _rows(d: Path, key, acol, tcol):
    """Yield (audio_bytes, raw_text) for one source, or nothing if not available."""
    p, idx = d / f"{key}.parquet", d / key / "index.jsonl"
    if pq is not None and p.exists():
        for row in pq.read_table(p, columns=[acol, tcol]).to_pylist():
            yield row[acol]["bytes"], row[tcol]
    elif idx.exists():
        for line in open(idx, encoding="utf-8"):
            r = json.loads(line)
            yield (d / key / r["file"]).read_bytes(), r["text"]


def load_dev_samples(data_root, max_per_source=None, max_seconds=None):
    """Return list of dicts: source, language, wav (np.float32 16 kHz), raw_text, text."""
    items = []
    d = Path(data_root) / "dev_samples"
    for key, (lang, acol, tcol) in SOURCES.items():
        n = 0
        for audio, raw_text in _rows(d, key, acol, tcol):
            wav = decode_audio(audio)
            text = normalize_for_asr(raw_text or "")
            if not text or (max_seconds and len(wav) / 16000 > max_seconds):
                continue
            items.append({"source": key, "language": lang, "wav": wav,
                          "raw_text": raw_text, "text": text})
            n += 1
            if max_per_source and n >= max_per_source:
                break
    return items
