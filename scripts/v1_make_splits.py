"""V1 (545 h plan): build leakage-safe train / val / test splits from the manifests.

Writes to data/splits_v1/ (the frozen pilot split in data/splits/ is not touched).

Roles
  train  hi: IndicVoices train (15 + 5 extra files), Kathbath train, Shrutilipi v1 (5 shards)
         en: People's Speech v1 (14 train shards) + NPTEL (alignment >= 0.85, capped so English ~= EN_TARGET_H)
         hi-en: MUCS train (all 23 shards) minus val speakers minus official-test speakers
  val    ~VAL_H per language, for checkpoint selection only:
         hi: IndicVoices official valid (whole speakers); en: People's Speech official validation
         (shows absent from training); hi-en: whole MUCS train speakers held out
  test   one file per test set, frozen (sha256 of ids):
         test_lahaja (hi), test_kathbath (hi; HF has no Kathbath test, its official valid is used),
         test_svarah (en), test_mucs (hi-en official test), test_pilot (the frozen pilot test, for
         comparison with the baseline; NOTE: its Hindi part shares newsreaders with Shrutilipi training).
Leakage removed from train
  * speakers / shows / courses that occur in any val or test set (same ID space only),
  * clips whose audio hash, or whose normalized transcript (>= TEXT_LEAK_MIN_CHARS), occurs in val/test,
  * exact audio duplicates inside train.
Usage: .venv/Scripts/python scripts/v1_make_splits.py
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase2_make_splits import en_series  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
SEED = CFG["seed"]
OUT = ROOT / "data/splits_v1"
MIN_DUR, MAX_DUR_TRAIN, MAX_DUR_EVAL = 0.5, 20.0, 60.0
SILENCE_DBFS = -55.0
WPS_MIN, WPS_MAX = 0.3, 6.0
TEXT_LEAK_MIN_CHARS = 25
NPTEL_MIN_ALIGN = 0.85
EN_TARGET_H = 200.0
VAL_H = 1.0


def load(key):
    p = ROOT / CFG["manifests_dir"] / f"{key}.jsonl"
    if not p.exists():
        raise SystemExit(f"missing manifest: {p} (run scripts/phase2_build_manifest.py {key})")
    rows = [json.loads(line) for line in open(p, encoding="utf-8")]
    for e in rows:
        if key.startswith("en_peoples_speech") and e["group"]:
            e["recording"] = e["group"]
            e["group"] = en_series(e["group"])
    return rows


def reject_reason(e, eval_split):
    if "decode_error" in e:
        return "decode_error"
    if not e["text_key"]:
        return "empty_text"
    if e["duration"] < MIN_DUR:
        return "too_short"
    if e["duration"] > (MAX_DUR_EVAL if eval_split else MAX_DUR_TRAIN):
        return "too_long"
    if e["rms_dbfs"] < SILENCE_DBFS:
        return "near_silent"
    if not eval_split:
        wps = len(e["text_key"].split()) / max(e["duration"], 1e-6)
        if not WPS_MIN <= wps <= WPS_MAX:
            return "speaking_rate"
        if e["source"] == "en_nptel" and (e.get("alignment_score") or 0) < NPTEL_MIN_ALIGN:
            return "low_alignment"
    return None


def filt(rows, eval_split, rejects):
    keep = []
    for e in rows:
        r = reject_reason(e, eval_split)
        if r:
            rejects[f"{e['source']}|{e['source_split']}|{r}"] += 1
        else:
            keep.append(e)
    return keep


def hours(rows):
    return sum(e["duration"] for e in rows) / 3600


def take_groups(rows, h, rng, key="group"):
    """Seeded whole groups until >= h hours."""
    g = defaultdict(list)
    for e in rows:
        g[e[key]].append(e)
    names = sorted(g, key=str)
    rng.shuffle(names)
    chosen, tot = set(), 0.0
    for n in names:
        if tot >= h * 3600:
            break
        chosen.add(n)
        tot += sum(e["duration"] for e in g[n])
    return chosen


def main():
    rng = random.Random(SEED)
    rejects, notes = Counter(), []
    train, val, tests = [], [], {}

    # ---------------- held-out sets ----------------
    tests["lahaja"] = filt(load("hi_lahaja"), True, rejects)
    tests["kathbath"] = filt([e for e in load("hi_kathbath") if e["source_split"] == "validation"], True, rejects)
    tests["svarah"] = filt(load("en_svarah"), True, rejects)
    mucs_pilot = load("hien_mucs")
    tests["mucs"] = filt([e for e in mucs_pilot if e["source_split"] == "test"], True, rejects)
    pilot_test = ROOT / CFG["splits_dir"] / "test.jsonl"
    tests["pilot"] = [json.loads(l) for l in open(pilot_test, encoding="utf-8")]
    notes.append("test_pilot = frozen pilot test (data/splits/test.jsonl), unchanged; its Hindi part "
                 "(Shrutilipi radio news) shares newsreaders with Shrutilipi training shards.")

    iv = load("hi_indicvoices")
    iv_val_pool = filt([e for e in iv if e["source_split"] == "validation"], True, rejects)
    va_spk = take_groups(iv_val_pool, VAL_H, rng)
    val += [e for e in iv_val_pool if e["group"] in va_spk]

    ps_pilot = load("en_peoples_speech")
    ps_val_pool = filt([e for e in ps_pilot if e["source_split"] == "validation"], True, rejects)

    # ---------------- training pools ----------------
    hi_tr = filt([e for e in iv if e["source_split"] == "train"], False, rejects)
    hi_tr += filt([e for e in load("hi_kathbath") if e["source_split"] == "train"], False, rejects)
    hi_tr += filt(load("hi_shrutilipi_v1"), False, rejects)

    ps_tr = filt(load("en_peoples_speech_v1"), False, rejects)
    ps_tr_series = {e["group"] for e in ps_tr}
    ps_val_pool = [e for e in ps_val_pool if e["group"] not in ps_tr_series]
    va_shows = take_groups(ps_val_pool, VAL_H, rng)
    val += [e for e in ps_val_pool if e["group"] in va_shows]

    nptel = filt(load("en_nptel"), False, rejects)
    nptel_cap = max(0.0, EN_TARGET_H - hours(ps_tr))
    keep_videos = take_groups(nptel, nptel_cap, rng, key="video_id")
    n_np = hours(nptel)
    nptel = [e for e in nptel if e["video_id"] in keep_videos]
    notes.append(f"en: People's Speech {hours(ps_tr):.1f} h; NPTEL {n_np:.1f} h after filters -> "
                 f"{hours(nptel):.1f} h ({len(keep_videos)} whole videos) to reach ~{EN_TARGET_H:.0f} h")

    mu_tr = filt(load("hien_mucs_v1"), False, rejects)
    mu_test_spk = {e["group"] for e in tests["mucs"]}
    mu_val_spk = take_groups([e for e in mu_tr if e["group"] not in mu_test_spk], VAL_H, rng)
    val += [e for e in mu_tr if e["group"] in mu_val_spk]
    mu_tr = [e for e in mu_tr if e["group"] not in mu_val_spk]

    # IndicVoices extra files (added 2026-12-07) go LAST, so every earlier selection and leakage/dedup
    # decision is identical to the first V1 split; the new split = old train + the new clips.
    iv_extra_p = ROOT / CFG["manifests_dir"] / "hi_indicvoices_extra.jsonl"
    iv_extra = filt(load("hi_indicvoices_extra"), False, rejects) if iv_extra_p.exists() else []
    train = hi_tr + ps_tr + nptel + mu_tr + iv_extra

    # ---------------- leakage removal ----------------
    held = val + [e for t in tests.values() for e in t]
    held_groups = {e["group"] for e in held if e.get("group")}
    held_audio = {e["audio_sha1"] for e in held if e.get("audio_sha1")}
    held_text = {e["text_key"] for e in held if len(e.get("text_key", "")) >= TEXT_LEAK_MIN_CHARS}
    leak, seen, kept = Counter(), set(), []
    for e in train:
        if e.get("group") in held_groups:
            leak[f"group_in_heldout|{e['source']}"] += 1
        elif e["audio_sha1"] in held_audio:
            leak[f"audio_in_heldout|{e['source']}"] += 1
        elif e["text_key"] in held_text:
            leak[f"text_in_heldout|{e['source']}"] += 1
        elif e["audio_sha1"] in seen:
            leak[f"internal_audio_dup|{e['source']}"] += 1
        else:
            seen.add(e["audio_sha1"])
            kept.append(e)
    train = kept

    # ---------------- write ----------------
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {"train": train, "val": val, **{f"test_{k}": v for k, v in tests.items()}}
    summary = {"notes": notes, "rejects": dict(sorted(rejects.items())), "leakage_removed": dict(sorted(leak.items())),
               "splits": {}, "frozen_sha256": {}}
    for name, rows in sets.items():
        rows = sorted(rows, key=lambda e: e["id"])
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fo:
            for e in rows:
                fo.write(json.dumps(e, ensure_ascii=False) + "\n")
        by = defaultdict(lambda: [0, 0.0])
        for e in rows:
            by[f"{e['language']}|{e['source']}"][0] += 1
            by[f"{e['language']}|{e['source']}"][1] += e["duration"] / 3600
        summary["splits"][name] = {k: {"clips": c, "hours": round(h, 2)} for k, (c, h) in sorted(by.items())}
        summary["splits"][name]["TOTAL_hours"] = round(hours(rows), 2)
        if name.startswith("test_"):
            summary["frozen_sha256"][name] = hashlib.sha256("\n".join(e["id"] for e in rows).encode()).hexdigest()
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
