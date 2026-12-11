"""Export development samples from parquet to plain audio files + index.jsonl.

Lets environments without pyarrow (the interim Python 3.10 torch env) read the samples.
Audio bytes are written unchanged (no re-encoding); soundfile detects the format.
Output: <data_root>/dev_samples/<source>/<row>.audio and <source>/index.jsonl

Usage (needs pyarrow, i.e. the main .venv): .venv/Scripts/python scripts/phase3_export_dev_samples.py
"""
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# source -> (language, audio column, text column); same as src/data/dev_samples.py (kept
# here so this script does not import torch)
SOURCES = {
    "hien_mucs": ("hi-en", "audio", "transcript"),
    "hi_shrutilipi": ("hi", "audio_filepath", "text"),
    "en_peoples_speech": ("en", "audio", "text"),
}


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    d = Path(cfg["data_root"]) / "dev_samples"
    for key, (lang, acol, tcol) in SOURCES.items():
        p = d / f"{key}.parquet"
        out = d / key
        if not p.exists():
            print(f"[{key}] no parquet yet, skipping")
            continue
        if (out / "index.jsonl").exists():
            print(f"[{key}] already exported, skipping")
            continue
        out.mkdir(exist_ok=True)
        cols = [acol, tcol] + (["speaker_id"] if key == "hien_mucs" else [])
        with open(out / "index.jsonl", "w", encoding="utf-8") as fo:
            for i, row in enumerate(pq.read_table(p, columns=cols).to_pylist()):
                (out / f"{i:05d}.audio").write_bytes(row[acol]["bytes"])
                fo.write(json.dumps({"row": i, "file": f"{i:05d}.audio", "text": row[tcol],
                                     "speaker_id": row.get("speaker_id")}, ensure_ascii=False) + "\n")
        print(f"[{key}] exported {i + 1} clips -> {out}")


if __name__ == "__main__":
    main()
