"""Rows for the extra Shrutilipi Hindi (hi_shrutilipi_v2, owner request 2026-12-08), with the V1 rules.

* per-clip filters: identical to scripts/v1_make_splits.py (reject_reason, training rules)
* leakage removal against every V1 held-out set (data/splits_v1/val + test_*) and v1_val_clean:
  same group, same audio hash, or same normalized transcript (>= 25 chars) -> dropped
* duplicates: audio already in V1 training (data/splits_v1/train.jsonl) or repeated inside the new rows -> dropped
Writes data/splits_v1/extra_hi_shrutilipi_v2.jsonl (+ .summary.json); pack it afterwards with
  .venv/Scripts/python scripts/phase3_pack_audio.py data/splits_v1/extra_hi_shrutilipi_v2.jsonl v1_hi_shrutilipi_v2
Usage: .venv/Scripts/python scripts/hi_more_make_rows.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v1_make_splits import TEXT_LEAK_MIN_CHARS, filt, load  # noqa: E402

SPLITS = ROOT / "data/splits_v1"


def rows(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def main():
    out = SPLITS / "extra_hi_shrutilipi_v2.jsonl"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    rejects = Counter()
    new = filt(load("hi_shrutilipi_v2"), False, rejects)

    held = rows(SPLITS / "val.jsonl")
    for p in sorted(SPLITS.glob("test_*.jsonl")):
        held += rows(p)
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    val_clean = rows(d / "v1_val_clean.jsonl")  # packed index rows: ids / groups / text, no audio hash
    held_groups = {e["group"] for e in held + val_clean if e.get("group")}
    held_audio = {e["audio_sha1"] for e in held if e.get("audio_sha1")}
    held_text = {e["text_key"] for e in held if len(e.get("text_key", "")) >= TEXT_LEAK_MIN_CHARS}
    held_text |= {e["text"] for e in val_clean if len(e.get("text", "")) >= TEXT_LEAK_MIN_CHARS}
    seen = {e["audio_sha1"] for e in rows(SPLITS / "train.jsonl") if e.get("audio_sha1")}

    leak, kept = Counter(), []
    for e in new:
        if e.get("group") in held_groups:
            leak["group_in_heldout"] += 1
        elif e["audio_sha1"] in held_audio:
            leak["audio_in_heldout"] += 1
        elif e["text_key"] in held_text:
            leak["text_in_heldout"] += 1
        elif e["audio_sha1"] in seen:
            leak["audio_dup_of_training_or_internal"] += 1
        else:
            seen.add(e["audio_sha1"])
            kept.append(e)
    kept.sort(key=lambda e: e["id"])
    with open(out, "w", encoding="utf-8") as f:
        for e in kept:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    summary = {"rows_in": sum(rejects.values()) + len(new), "rejects": dict(rejects), "leakage_removed": dict(leak),
               "kept_clips": len(kept), "kept_hours": round(sum(e["duration"] for e in kept) / 3600, 2),
               "shards": sorted({e["group"] for e in kept})}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
