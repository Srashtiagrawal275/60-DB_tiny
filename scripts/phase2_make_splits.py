"""Phase 2: build leakage-safe train/val/test splits from the manifests.

Rules (see docs/data_audit.md):
  * Quality filters: decode errors, empty text, too short/long, near-silent audio.
  * en  (People's Speech): train = downloaded train shards; val/test sampled by
        source recording from the official validation/test splits. Any recording
        present in val/test is removed from train. val and test are recording-disjoint.
  * hi-en (MUCS): test = official test (frozen). Test speakers are removed from
        train if they also appear there. val = whole speakers drawn from train.
  * hi  (Shrutilipi, if present): no speaker IDs -> clip-level split, documented risk.
  * Cross-split leakage: exact audio hash or long identical normalized transcript
        shared with val/test -> removed from train. Exact audio dups inside train dropped.
Outputs: data/splits/{train,val,test}.jsonl, split_summary.json, test_FROZEN.sha256

Usage: .venv/Scripts/python scripts/phase2_make_splits.py
"""
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
RNG = random.Random(CFG["seed"])
MIN_DUR, MAX_DUR_TRAIN, MAX_DUR_EVAL = 0.5, 20.0, 60.0
SILENCE_DBFS = -55.0
TEXT_LEAK_MIN_CHARS = 25
WPS_MIN, WPS_MAX = 0.3, 6.0  # training-only speaking-rate filter (words/sec)
PILOT = CFG.get("pilot", {})
VAL_HOURS, TEST_HOURS = PILOT.get("val_hours", 3.0), PILOT.get("test_hours", 5.0)
EN_TEST_MAX_H_PER_REC = PILOT.get("en_test_max_hours_per_recording")


ROLE_OVERRIDE = PILOT.get("role_override", {})


def en_series(group):
    """People's Speech show/series from a recording id, so episodes of one show (same host)
    stay on one side of the split. 'ps:Let_s_Talk_Healthy_Pets_-_Part_2' -> 'let_s_talk_healthy_pets',
    'ps:gov.house.ogr.ra.20110406.2' -> 'gov.house.ogr.ra', 'ps:snafuinfinitytalking-news_012219'
    -> 'snafuinfinitytalking-news', 'ps:BOS012317' -> 'bos'."""
    name = group.split(":", 1)[1].split("_-_")[0].lower()
    toks = re.split(r"([._])", name)
    while len(toks) > 1 and re.fullmatch(r"[\d-]+", toks[-1]):
        toks = toks[:-2]
    return "ps-series:" + re.sub(r"\d+$", "", "".join(toks)).strip("._-")


def load(key):
    p = ROOT / CFG["manifests_dir"] / f"{key}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(line) for line in open(p, encoding="utf-8")]
    over = ROLE_OVERRIDE.get(key, {})
    for e in rows:
        e["orig_source_split"] = e["source_split"]
        e["source_split"] = over.get(e["parquet"], e["source_split"])
        if key == "en_peoples_speech":
            e["recording"] = e["group"]
            e["group"] = en_series(e["group"])
    return rows


def reject_reason(ex, eval_split):
    if "decode_error" in ex:
        return "decode_error"
    if not ex["text_key"]:
        return "empty_text"
    if ex["duration"] < MIN_DUR:
        return "too_short"
    if ex["duration"] > (MAX_DUR_EVAL if eval_split else MAX_DUR_TRAIN):
        return "too_long"
    if ex["rms_dbfs"] < SILENCE_DBFS:
        return "near_silent"
    return None


def filt(rows, eval_split, rejects):
    keep = []
    for ex in rows:
        r = reject_reason(ex, eval_split)
        if r:
            rejects[(ex["source"], ex["source_split"], r)] += 1
        else:
            keep.append(ex)
    return keep


def cap_per_group(rows, max_hours):
    """Keep at most max_hours per group (seeded random clips), so few long recordings can't dominate."""
    if not max_hours:
        return rows
    groups = defaultdict(list)
    for ex in rows:
        groups[ex["group"]].append(ex)
    out = []
    for g in sorted(groups):
        clips = sorted(groups[g], key=lambda e: e["id"])
        RNG.shuffle(clips)
        out += cap_hours(clips, max_hours)
    return out


def take_groups(rows, hours):
    groups = defaultdict(list)
    for ex in rows:
        groups[ex["group"]].append(ex)
    names = sorted(groups)
    RNG.shuffle(names)
    chosen, tot = [], 0.0
    for g in names:
        if tot >= hours * 3600:
            break
        chosen.append(g)
        tot += sum(e["duration"] for e in groups[g])
    return set(chosen)


def cap_hours(rows, hours):
    out, tot = [], 0.0
    for e in rows:
        if tot >= hours * 3600:
            break
        out.append(e)
        tot += e["duration"]
    return out


def main():
    rejects = Counter()
    notes = []
    split = {"train": [], "val": [], "test": []}

    en = load("en_peoples_speech")
    if en:
        tr = filt([e for e in en if e["source_split"] == "train"], False, rejects)
        va_pool = filt([e for e in en if e["source_split"] == "validation"], True, rejects)
        te_pool = filt([e for e in en if e["source_split"] == "test"], True, rejects)
        # Owner decision 2026-12-02 evening: English val/test use only shows (series) that do NOT
        # occur in the English training data, so no training clips are lost to show-level
        # leakage removal (v1 split lost 2.4 h of training this way).
        tr_series = {e["group"] for e in tr}
        n_te, n_va = len(te_pool), len(va_pool)
        te_pool = [e for e in te_pool if e["group"] not in tr_series]
        va_pool = [e for e in va_pool if e["group"] not in tr_series]
        notes.append(f"en: val/test restricted to shows absent from training "
                     f"(test pool {n_te}->{len(te_pool)} clips, val pool {n_va}->{len(va_pool)} clips)")
        te_pool = cap_per_group(te_pool, EN_TEST_MAX_H_PER_REC)
        te_groups = take_groups(te_pool, TEST_HOURS)
        va_pool = [e for e in va_pool if e["group"] not in te_groups]
        va_groups = take_groups(va_pool, VAL_HOURS)
        held = te_groups | va_groups
        n0 = len(tr)
        tr = [e for e in tr if e["group"] not in held]
        notes.append(f"en: removed {n0 - len(tr)} train clips whose show/series is in val/test")
        split["train"] += tr
        split["val"] += [e for e in va_pool if e["group"] in va_groups]
        split["test"] += [e for e in te_pool if e["group"] in te_groups]

    mu = load("hien_mucs")
    if mu:
        tr = filt([e for e in mu if e["source_split"] == "train"], False, rejects)
        te = filt([e for e in mu if e["source_split"] == "test"], True, rejects)
        te_spk = {e["group"] for e in te}
        overlap = sorted(te_spk & {e["group"] for e in tr})
        notes.append(f"hi-en: {len(overlap)} official-test speakers also appear in train: {overlap[:10]}")
        n0 = len(tr)
        tr = [e for e in tr if e["group"] not in te_spk]
        notes.append(f"hi-en: removed {n0 - len(tr)} train clips from test speakers")
        va_groups = take_groups(tr, VAL_HOURS)
        split["val"] += [e for e in tr if e["group"] in va_groups]
        split["train"] += [e for e in tr if e["group"] not in va_groups]
        split["test"] += te

    hi = load("hi_shrutilipi")
    if hi:
        notes.append("hi: no speaker IDs; shard-disjoint split (1 test shard, 1 val shard, "
                     "3 train shards). Speaker overlap across shards is possible and unmeasured.")
        tr = filt([e for e in hi if e["source_split"] == "train"], False, rejects)
        va = filt([e for e in hi if e["source_split"] == "validation"], True, rejects)
        te = filt([e for e in hi if e["source_split"] == "test"], True, rejects)
        RNG.shuffle(va)
        RNG.shuffle(te)
        split["train"] += tr
        split["val"] += cap_hours(va, VAL_HOURS)
        split["test"] += cap_hours(te, TEST_HOURS)
    else:
        notes.append("hi: manifest not present")

    # Training-only filter: implausible speaking rate suggests transcript/audio mismatch
    # (mostly ~1 s People's Speech clips carrying a long transcript). Held-out sets untouched.
    n0 = len(split["train"])
    split["train"] = [e for e in split["train"]
                      if WPS_MIN <= len(e["text_key"].split()) / max(e["duration"], 1e-6) <= WPS_MAX]
    rejects[("all", "train", f"speaking_rate_outside_{WPS_MIN}-{WPS_MAX}_wps")] += n0 - len(split["train"])

    # Cross-split leakage by audio hash / long identical transcript.
    held_audio = {e["audio_sha1"] for s in ("val", "test") for e in split[s]}
    held_text = {e["text_key"] for s in ("val", "test") for e in split[s]
                 if len(e["text_key"]) >= TEXT_LEAK_MIN_CHARS}
    seen, tr2, leak = set(), [], Counter()
    for e in split["train"]:
        if e["audio_sha1"] in held_audio:
            leak["train_audio_in_heldout"] += 1
        elif e["text_key"] in held_text:
            leak[f"train_text_in_heldout:{e['language']}"] += 1
        elif e["audio_sha1"] in seen:
            leak["train_internal_audio_dup"] += 1
        else:
            seen.add(e["audio_sha1"])
            tr2.append(e)
    split["train"] = tr2
    vt_audio = {e["audio_sha1"] for e in split["val"]} & {e["audio_sha1"] for e in split["test"]}
    leak["val_test_audio_overlap"] = len(vt_audio)

    out = ROOT / CFG["splits_dir"]
    out.mkdir(parents=True, exist_ok=True)
    summary = {"notes": notes, "rejects": {"|".join(k): v for k, v in sorted(rejects.items())},
               "leakage_removed": dict(leak), "splits": {}}
    for s, rows in split.items():
        rows.sort(key=lambda e: e["id"])
        with open(out / f"{s}.jsonl", "w", encoding="utf-8") as fo:
            for e in rows:
                fo.write(json.dumps(e, ensure_ascii=False) + "\n")
        by = defaultdict(lambda: {"clips": 0, "hours": 0.0, "groups": set()})
        for e in rows:
            b = by[e["language"]]
            b["clips"] += 1
            b["hours"] += e["duration"] / 3600
            b["groups"].add(e["group"])
        summary["splits"][s] = {k: {"clips": v["clips"], "hours": round(v["hours"], 2),
                                    "groups": len(v["groups"] - {None})} for k, v in sorted(by.items())}
    ids = "\n".join(e["id"] for e in split["test"]).encode("utf-8")
    (out / "test_FROZEN.sha256").write_text(hashlib.sha256(ids).hexdigest() + "  test.jsonl ids\n")
    (out / "split_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
