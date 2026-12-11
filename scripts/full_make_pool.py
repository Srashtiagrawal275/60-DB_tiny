"""Clean full-training pool as an INDEX-ONLY packed set (owner decisions 2026-12-07/08).

Writes <packed>/v1_clean_pool.jsonl + .meta.json (no .pcm; each item carries "pcm_set" + offset into an existing
packed file, read by src/data/packed.py). D: has too little free space for a ~34 GB copy.

Sources (clean only, as in E2 / scripts/e2_make_sets.py):
  hi    : Kathbath + Shrutilipi from v1_train, minus the reserved Kathbath val speakers
  en    : v1_en_nptel_3h (NPTEL, <= 3 h per course), minus the 4 reserved val courses
          (v1_train's own NPTEL clips are NOT used: the 3 h/course set replaces them)
  hi-en : MUCS from v1_train
Excluded: People's Speech and unfiltered IndicVoices (owner: poor audio; only the filtered v1_hi_iv_clean may be
added via --extra), reserved groups (data/e2_reserved_groups.json).
Checks: no id and no group overlap with any validation/test set in the packed dir.
Extra packed sets (2026-12-08, more Hindi) can be appended whole: --extra v1_hi_iv_clean,v1_hi_shrutilipi_v2
(index-only sets keep their own "pcm_set"; ordinary packed sets get pcm_set = the set name).
Usage: .venv310gpu/Scripts/python scripts/full_make_pool.py [name] [--extra set1,set2]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
HELD_OUT = ["v1_val", "v1_val_clean", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs", "v1_test_pilot",
            "v1_test_svarah"]


def load(d, name):
    return [json.loads(line) for line in open(d / f"{name}.jsonl", encoding="utf-8")]


def main():
    args = sys.argv[1:]
    extra = []
    if "--extra" in args:
        k = args.index("--extra")
        extra = args[k + 1].split(",")
        args = args[:k] + args[k + 2:]
    name = args[0] if args else "v1_clean_pool"
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    for ext in (".jsonl", ".meta.json", ".pcm"):
        assert not (d / f"{name}{ext}").exists(), f"{name}{ext} exists; refusing to overwrite"
    res = json.loads((ROOT / "data/e2_reserved_groups.json").read_text(encoding="utf-8"))
    reserved = set(res["hi_kathbath_speakers"]) | set(res["en_nptel_courses"])

    items = []
    for it in load(d, "v1_train"):
        if it["source"] in ("hi_kathbath", "hi_shrutilipi_v1", "hien_mucs_v1") and it["group"] not in reserved:
            items.append(dict(it, pcm_set="v1_train"))
    for it in load(d, "v1_en_nptel_3h"):
        if it["group"] not in reserved:
            items.append(dict(it, pcm_set="v1_en_nptel_3h"))

    for s in extra:
        for it in load(d, s):
            assert it["group"] not in reserved
            items.append(dict(it, pcm_set=it.get("pcm_set", s)))

    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate ids in pool"
    held_ids, held_groups = set(), set()
    for s in HELD_OUT:
        for it in load(d, s):
            held_ids.add(it["id"])
            held_groups.add(it["group"])
    assert not (set(ids) & held_ids), "pool shares clip ids with a validation/test set"
    shared_groups = {it["group"] for it in items} & held_groups
    assert not shared_groups, f"pool shares groups with validation/test sets: {sorted(shared_groups)[:10]}"

    items.sort(key=lambda it: (it["language"], it["id"]))
    with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    by_src, by_lang = defaultdict(float), defaultdict(float)
    for it in items:
        by_src[f"{it['language']}|{it['source']}"] += it["n"] / SR / 3600
        by_lang[it["language"]] += it["n"] / SR / 3600
    meta = {"name": name, "index_only": True, "pcm_sets": sorted({it["pcm_set"] for it in items}),
            "clips": len(items), "hours": round(sum(by_lang.values()), 3), "sample_rate": SR,
            "text_normalization": "tn-v1", "script": "scripts/full_make_pool.py", "extra_sets": extra,
            "hours_by_language": {k: round(v, 2) for k, v in sorted(by_lang.items())},
            "hours_by_source": {k: round(v, 2) for k, v in sorted(by_src.items())},
            "excluded_reserved_groups": sorted(reserved), "checked_disjoint_from": HELD_OUT}
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
