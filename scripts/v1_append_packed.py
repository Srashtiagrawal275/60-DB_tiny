"""Append one packed set onto an existing packed set IN PLACE (no full copy; needs only the part's space).

    <data_root>/packed/<part>.*  appended to  <data_root>/packed/<name>.*

Safety: the existing index and meta are backed up first (<name>.jsonl.bak / .meta.json.bak). The PCM is
appended at its current end; if anything fails, truncating <name>.pcm back to the size recorded in the
backup meta ("pcm_bytes_before_append") restores the original.
Usage: .venv/Scripts/python scripts/v1_append_packed.py <name> <part>
"""
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    name, part = sys.argv[1], sys.argv[2]
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    d = Path(cfg["data_root"]) / "packed"
    pcm, idx, meta_p = d / f"{name}.pcm", d / f"{name}.jsonl", d / f"{name}.meta.json"
    pmeta = json.load(open(d / f"{part}.meta.json", encoding="utf-8"))
    meta = json.load(open(meta_p, encoding="utf-8"))
    before = pcm.stat().st_size
    assert before % 2 == 0
    # existing index must end exactly at the PCM end
    last_end = 0
    ids = set()
    for line in open(idx, encoding="utf-8"):
        it = json.loads(line)
        last_end = max(last_end, it["offset"] + it["n"])
        ids.add(it["id"])
    assert last_end * 2 == before, f"index ends at {last_end} samples, pcm has {before // 2}"
    new = [json.loads(line) for line in open(d / f"{part}.jsonl", encoding="utf-8")]
    dup = [it["id"] for it in new if it["id"] in ids]
    assert not dup, f"{len(dup)} clips already in {name}, e.g. {dup[:3]}"
    assert pmeta["text_normalization"] == meta["text_normalization"]

    shutil.copy2(idx, d / f"{name}.jsonl.bak")
    meta["pcm_bytes_before_append"] = before
    (d / f"{name}.meta.json.bak").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    with open(pcm, "ab") as fo, open(d / f"{part}.pcm", "rb") as src:
        shutil.copyfileobj(src, fo, 64 << 20)
    off = before // 2
    with open(idx, "a", encoding="utf-8") as fi:
        for it in new:
            it["offset"] += off
            fi.write(json.dumps(it, ensure_ascii=False) + "\n")
    after = pcm.stat().st_size
    assert after == before + (d / f"{part}.pcm").stat().st_size
    meta.pop("pcm_bytes_before_append")
    meta.setdefault("appended", []).append(pmeta)
    meta["clips"] += pmeta["clips"]
    meta["hours"] = round(after / 2 / 16000 / 3600, 3)
    meta_p.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for ext in (".pcm", ".jsonl", ".meta.json"):
        (d / f"{part}{ext}").unlink()
    print(json.dumps({"name": name, "clips": meta["clips"], "hours": meta["hours"], "appended": part}))


if __name__ == "__main__":
    main()
