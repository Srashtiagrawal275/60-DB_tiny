"""Merge packed parts (scripts/phase3_pack_audio.py output) into one packed set.

    <data_root>/packed/<part>.pcm/.jsonl/.meta.json  (k parts)  ->  <data_root>/packed/<name>.pcm/.jsonl/.meta.json

PCM bytes are appended part by part and index offsets are shifted. Each part is deleted right after it
has been appended, so peak extra disk use is one part. The merged meta records the parts.
Usage: .venv/Scripts/python scripts/v1_merge_packed.py <name> <part1> <part2> ...
"""
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    name, parts = sys.argv[1], sys.argv[2:]
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    d = Path(cfg["data_root"]) / "packed"
    for p in parts:  # all parts must be complete before anything is touched
        assert (d / f"{p}.meta.json").exists(), f"part not finished: {p}"
    metas = [json.load(open(d / f"{p}.meta.json", encoding="utf-8")) for p in parts]
    tmp_pcm, tmp_idx = d / f"{name}.pcm.tmp", d / f"{name}.jsonl.tmp"
    offset, clips = 0, 0
    with open(tmp_pcm, "wb") as fp, open(tmp_idx, "w", encoding="utf-8") as fi:
        for p in parts:
            with open(d / f"{p}.pcm", "rb") as src:
                shutil.copyfileobj(src, fp, 64 << 20)
            n_samples = 0
            for line in open(d / f"{p}.jsonl", encoding="utf-8"):
                it = json.loads(line)
                it["offset"] += offset
                n_samples = max(n_samples, it["offset"] - offset + it["n"])
                fi.write(json.dumps(it, ensure_ascii=False) + "\n")
                clips += 1
            size = (d / f"{p}.pcm").stat().st_size // 2
            assert size == n_samples, f"{p}: pcm has {size} samples, index ends at {n_samples}"
            offset += size
            for ext in (".pcm", ".jsonl", ".meta.json"):
                (d / f"{p}{ext}").unlink()
            print(f"[{name}] appended {p}", flush=True)
    tmp_pcm.replace(d / f"{name}.pcm")
    tmp_idx.replace(d / f"{name}.jsonl")
    meta = {"name": name, "parts": metas, "clips": clips, "hours": round(offset / 16000 / 3600, 3),
            "sample_rate": 16000, "dtype": "int16 little-endian",
            "text_normalization": metas[0]["text_normalization"]}
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "parts"}))


if __name__ == "__main__":
    main()
