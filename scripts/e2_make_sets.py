"""E2 data (owner decisions 2026-12-07): clean-source ~9.5 h training subset + clean validation set.

Clean sources only (owner: IndicVoices / People's Speech audio is poor): Kathbath, Shrutilipi (v1_train),
NPTEL 3 h/course (v1_en_nptel_3h), MUCS (v1_train / v1_val).

v1_val_clean (fixed validation, ~1 h per language), groups RESERVED (keep them out of all future training):
  hi    : Kathbath clips of 8 reserved speakers (seeded), ~1 h
  en    : NPTEL clips of 4 reserved courses (seeded, chosen among the 34 courses not in v1_train), ~1 h,
          spread evenly over the 4 courses
  hi-en : the MUCS part of v1_val, unchanged (already speaker-disjoint from MUCS training)
v1_e2_train_clean (~9.5 h, V1 language proportions hi 42 % / en 40 % / hi-en 18 %), random clips (seed 1234)
  from the non-reserved groups: hi = Kathbath + Shrutilipi by their V1 hour ratio, en = NPTEL, hi-en = MUCS.
Writes NEW packed sets only (v1_train, v1_val, v1_en_nptel_3h are read). Also writes
data/e2_reserved_groups.json (the reserved speakers/courses).
Usage: .venv310gpu/Scripts/python scripts/e2_make_sets.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
SEED = 1234
TRAIN_H = 9.5
PROP = {"hi": 0.42, "en": 0.40, "hi-en": 0.18}
VAL_H = 1.0


def load(d, name):
    return [dict(json.loads(line), _set=name) for line in open(d / f"{name}.jsonl", encoding="utf-8")]


def take_hours(items, h, rng):
    items = list(items)
    rng.shuffle(items)
    out, tot = [], 0.0
    for it in items:
        if tot >= h * 3600:
            break
        out.append(it)
        tot += it["n"] / SR
    return out


def write_set(d, name, items):
    for ext in (".pcm", ".jsonl", ".meta.json"):
        assert not (d / f"{name}{ext}").exists(), f"{name}{ext} exists; refusing to overwrite"
    pcms = {}
    off = 0
    with open(d / f"{name}.pcm", "wb") as fp, open(d / f"{name}.jsonl", "w", encoding="utf-8") as fi:
        for it in items:
            s = it["_set"]
            if s not in pcms:
                pcms[s] = np.memmap(d / f"{s}.pcm", dtype="<i2", mode="r")
            fp.write(np.asarray(pcms[s][it["offset"]: it["offset"] + it["n"]]).tobytes())
            rec = {k: v for k, v in it.items() if k != "_set"}
            rec.update(offset=off, source_set=s, source_offset=it["offset"])
            fi.write(json.dumps(rec, ensure_ascii=False) + "\n")
            off += it["n"]
    by = defaultdict(float)
    for it in items:
        by[f"{it['language']}|{it['source']}"] += it["n"] / SR / 3600
    meta = {"name": name, "clips": len(items), "hours": round(off / SR / 3600, 4), "sample_rate": SR,
            "dtype": "int16 little-endian", "text_normalization": "tn-v1", "script": "scripts/e2_make_sets.py",
            "hours_by_source": {k: round(v, 3) for k, v in sorted(by.items())}}
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    d = Path(cfg["data_root"]) / "packed"
    tr = load(d, "v1_train")
    va = load(d, "v1_val")
    np3 = load(d, "v1_en_nptel_3h")
    v1_courses = {it["group"] for it in tr if it["source"] == "en_nptel"}
    kb = [it for it in tr if it["source"] == "hi_kathbath"]
    sh = [it for it in tr if it["source"] == "hi_shrutilipi_v1"]
    mu = [it for it in tr if it["source"] == "hien_mucs_v1"]
    max_n = 20 * SR

    rng = random.Random(SEED)
    # ---- reserve validation groups ----
    kb_spk = sorted({it["group"] for it in kb})
    rng.shuffle(kb_spk)
    kb_hours = defaultdict(float)
    for it in kb:
        kb_hours[it["group"]] += it["n"] / SR / 3600
    res_kb, h = [], 0.0
    for g in kb_spk:  # 8 speakers, or more if 8 do not give 1 h
        if len(res_kb) >= 8 and h >= VAL_H:
            break
        res_kb.append(g)
        h += kb_hours[g]
    new_courses = sorted({it["group"] for it in np3} - v1_courses)
    rng.shuffle(new_courses)
    res_np = sorted(new_courses[:4])
    reserved = set(res_kb) | set(res_np)

    val_hi = take_hours([it for it in kb if it["group"] in res_kb and it["n"] <= max_n], VAL_H, rng)
    val_en = []
    for c in res_np:
        val_en += take_hours([it for it in np3 if it["group"] == c and it["n"] <= max_n], VAL_H / 4, rng)
    val_mu = [it for it in va if it["language"] == "hi-en"]
    val = sorted(val_hi + val_en + val_mu, key=lambda it: (it["language"], it["id"]))

    # ---- training subset (non-reserved groups only) ----
    sh_ratio = 34.5 / (42.9 + 34.5)  # Shrutilipi share of clean V1 Hindi hours
    pool_kb = [it for it in kb if it["group"] not in reserved]
    pool_np = [it for it in np3 if it["group"] not in reserved]
    train = (take_hours(pool_kb, TRAIN_H * PROP["hi"] * (1 - sh_ratio), rng)
             + take_hours(sh, TRAIN_H * PROP["hi"] * sh_ratio, rng)
             + take_hours(pool_np, TRAIN_H * PROP["en"], rng)
             + take_hours(mu, TRAIN_H * PROP["hi-en"], rng))
    train = sorted(train, key=lambda it: (it["language"], it["id"]))
    assert not ({it["group"] for it in train} & reserved)
    assert not ({it["id"] for it in train} & {it["id"] for it in val})

    (ROOT / "data/e2_reserved_groups.json").write_text(json.dumps(
        {"purpose": "groups held out for v1_val_clean; exclude from all future training sets",
         "hi_kathbath_speakers": res_kb, "en_nptel_courses": res_np,
         "hi_en": "MUCS v1_val speakers (already excluded from v1_train)"}, indent=1), encoding="utf-8")
    mv = write_set(d, "v1_val_clean", val)
    mt = write_set(d, "v1_e2_train_clean", train)
    print(json.dumps({"v1_val_clean": mv, "v1_e2_train_clean": mt,
                      "train_groups": Counter(it["source"] for it in train),
                      "train_distinct_groups": len({it["group"] for it in train})}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
