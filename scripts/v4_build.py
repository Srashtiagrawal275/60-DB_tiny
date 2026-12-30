"""V4 full training mix + pilot subset (owner 2026-12-16: "prepare all the data hindi hinglish and english ... after
preparing them only after you can take the amount of data that is needed to run 2000 updates"). No training.

Stages (each refuses to overwrite its outputs):
  pack   Pack the QC-passed Vaani train-split clips that were downloaded but not selected for V3 (selection caps only)
         into NEW audio set C:/STT-60db-data-c/packed/v4_vaani_extra; verify every clip bit-for-bit against its raw
         WAV. Raw WAVs are NOT deleted.
  build  Index-only lists on D:/STT-60db-data/packed (no audio copied):
           v4_full      every usable clip once (unique), all sources
           v4_full_w    v4_full with Vaani clips listed 3 times (sampling weight; the only source with all three
                        languages from the same speakers / phones)
  weighted  v4_full_w4 (2026-12-16, after the pilot + per-source probe, docs/V4_DATA_DECISION.md): v4_full with
         Vaani listed 4 times and NISP Hindi 2 times, everything else once (Vaani ~36 % of a pass, was 30 %).
  check  Every clip readable inside its .pcm, tokenizer has no <unk>, zero eval speakers / transcripts, 1-20 s.
  pilot  v4_pilot_2k: stratified (source x language) random sample of v4_full with the same proportions and the same
         Vaani weight as v4_full_w, sized for ~2,000 updates of 36 s x 8 (147 h of audio, measured from run
         m2_v3_r1: 0.0735 h of audio per update).

Sources (docs/V2_FIX_PLAN.md rules R1-R6 already applied to v2_pool; re-applied here to everything):
  v2_pool (IndicVoices clean, Kathbath, Shrutilipi v1, CV27 hi, MUCS, NPTEL <=45 min/course, CV21/CV27 India, NISP en)
  + v3_gate_train parts not in v2_pool (Vaani 10/10/10 h, NISP Hindi aligned) + v4_vaani_extra
  MUCS relabelled by the words of its transcript (as scripts/mucs_balanced_build.py): >=70 % English words -> en,
  no English word -> hi, otherwise hi-en.
Excluded: People's Speech (edge review never done), IndicVoices outside the clean subset, Shrutilipi v2 (duplicate
download), NPTEL above the per-course cap, every evaluation/test set, speaker and transcript.
"""
import collections
import hashlib
import json
import random
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PC = Path("C:/STT-60db-data-c/packed")
PD = Path("D:/STT-60db-data/packed")
EXP = ROOT / "experiments" / "v4"
SEED = 20261216
VAANI_WEIGHT = 3
PILOT_HOURS = 147.0
EVAL_SETS = ["v1_val", "v1_val_clean", "v1_test_svarah", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs",
             "v1_test_pilot", "v1_cv27_india_dev", "v1_cv27_hi_test", "pilot_v2_val", "v2_mon_nisp_en",
             "v3_eval_vaani", "v3_eval_nisp"]
LAT = re.compile(r"[a-z]")
DEV = re.compile(r"[\u0900-\u097F]")
DIGIT = re.compile(r"[0-9\u0966-\u096F]")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def wjl(p, items):
    assert not Path(p).exists(), f"{p} exists; refusing to overwrite"
    with open(p, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def hours(items):
    return sum(it["n"] for it in items) / 16000 / 3600


def table(items):
    h = collections.defaultdict(float)
    for it in items:
        h[f"{it['source']}|{it['language']}"] += it["n"] / 16000 / 3600
    return {k: round(v, 2) for k, v in sorted(h.items())}


def by_lang(items):
    return {L: round(sum(it["n"] for it in items if it["language"] == L) / 16000 / 3600, 2) for L in ("hi", "hi-en", "en")}


def mucs_lang(text, default):
    w = text.split()
    if not w:
        return default
    en = sum(1 for x in w if LAT.search(x) and not DEV.search(x))
    if en / len(w) >= 0.7:
        return "en"
    return "hi" if en == 0 else "hi-en"


# ---------------------------------------------------------------------------------------------------------- pack
def stage_pack():
    import soundfile as sf
    sys.modules.setdefault("soxr", types.ModuleType("soxr"))  # inputs are 16 kHz already; Writer never resamples
    import v2_pack
    import v3_pack
    assert v2_pack.OUT == PC
    used = {d["id"] for d in jl(PC / "v3_vaani_train.jsonl")} | {d["id"] for d in jl(PC / "v3_vaani_eval.jsonl")}
    dropped = {d["id"] for d in jl(ROOT / "experiments/vaani/dropped_by_owner_review.jsonl")}
    rows = [r for r in jl(ROOT / "experiments/vaani/candidates_qc.jsonl")
            if r["id"] not in used and r["id"] not in dropped and r["split"] == "train"
            and not r.get("text_reject") and not r.get("audio_reject") and Path(r["wav"]).exists()]
    print(f"pack: {len(rows)} clips, {sum(r['dur'] for r in rows) / 3600:.2f} h", flush=True)
    items = [v3_pack.vaani_item(r) for r in rows]
    t0 = time.time()
    w = v2_pack.Writer("v4_vaani_extra", "mixed")
    for it in items:
        x, sr = sf.read(it["raw_wav"], dtype="int16", always_2d=True)
        assert sr == 16000 and x.shape[1] == 1, (it["id"], sr, x.shape)
        w.script = "latin" if it["language"] == "en" else "devanagari"
        w.add(it, x[:, 0].copy())
    w.close({"source": "Vaani (ARTPARK-IISc/Vaani-transcription-part, CC BY 4.0)",
             "selection": "QC-passed train-split candidates not selected for V3 (V3 speaker/district caps only); "
                          "same audit QC as v3_vaani_train", "script_v4": "scripts/v4_build.py"})
    bad = 0
    pcm = np.memmap(PC / "v4_vaani_extra.pcm", dtype="<i2", mode="r")
    for it in jl(PC / "v4_vaani_extra.jsonl"):
        x, _ = sf.read(it["raw_wav"], dtype="int16")
        bad += not np.array_equal(pcm[it["offset"]: it["offset"] + it["n"]], x)
    del pcm
    print(f"pack: verify mismatches {bad}, {(time.time() - t0) / 60:.1f} min (raw WAVs kept)", flush=True)
    assert bad == 0


# --------------------------------------------------------------------------------------------------------- build
def stage_build():
    from src.text.tokenizer import Tokenizer
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    EXP.mkdir(parents=True, exist_ok=True)
    eval_groups, eval_text = set(), set()
    for n in EVAL_SETS:
        for d in jl(PD / f"{n}.jsonl"):
            eval_groups.add(d["group"]); eval_text.add(d["text"])
    extra = [{**d, "pcm_set": str(PC / "v4_vaani_extra").replace("\\", "/")} for d in jl(PC / "v4_vaani_extra.jsonl")]
    cand = jl(PD / "v2_pool.jsonl") + jl(PD / "v3_gate_train.jsonl") + extra
    seen, items, drop = set(), [], collections.Counter()
    for d in cand:
        if d["id"] in seen:
            continue
        seen.add(d["id"])
        d = {k: v for k, v in d.items() if k not in ("raw_wav",)}
        if d["source"].startswith("hien_mucs"):
            d["language"] = mucs_lang(d["text"], d["language"])
        sec = d["n"] / 16000
        why = ("eval_speaker" if d["group"] in eval_groups else "eval_transcript" if d["text"] in eval_text
               else "digits" if DIGIT.search(d["text"]) else "duration" if not 1.0 <= sec <= 20.0
               else "unk_or_empty" if (not d["text"].strip() or tok.unk_id in tok.encode(d["text"])) else None)
        if why:
            drop[f"{d['source']}|{why}"] += 1
            continue
        items.append(d)
    # repeat cap: <= 3 copies of a transcript (MUCS <= 2), seeded, keep first seen otherwise
    rng = random.Random(SEED)
    rng.shuffle(items)
    cnt, kept = collections.Counter(), []
    for d in items:
        cap = 2 if d["source"].startswith("hien_mucs") else 3
        if cnt[d["text"]] >= cap:
            drop[f"{d['source']}|repeat_cap"] += 1
            continue
        cnt[d["text"]] += 1
        kept.append(d)
    kept.sort(key=lambda d: (d["source"], d["id"]))
    weighted = [d for d in kept for _ in range(VAANI_WEIGHT if d["source"].startswith("vaani") else 1)]
    report = {"created": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "vaani_weight": VAANI_WEIGHT,
              "dropped": dict(sorted(drop.items()))}
    for name, its in (("v4_full", kept), ("v4_full_w", weighted)):
        wjl(PD / f"{name}.jsonl", its)
        meta = {"name": name, "index_only": True, "clips": len(its), "hours": round(hours(its), 3),
                "hours_by_language": by_lang(its), "hours_by_source_language": table(its),
                "speaker_groups": len({d["group"] for d in its}),
                "pcm_sets": sorted({d["pcm_set"] for d in its}), "script": "scripts/v4_build.py",
                "created": report["created"],
                "jsonl_sha256": hashlib.sha256((PD / f"{name}.jsonl").read_bytes()).hexdigest()}
        (PD / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        report[name] = meta
        print(name, meta["clips"], meta["hours"], meta["hours_by_language"], flush=True)
    (EXP / "build_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("dropped:", report["dropped"])


# --------------------------------------------------------------------------------------------------------- check
def stage_check(name):
    from src.text.tokenizer import Tokenizer
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    its = jl(PD / f"{name}.jsonl")
    eval_groups, eval_text = set(), set()
    for n in EVAL_SETS:
        for d in jl(PD / f"{n}.jsonl"):
            eval_groups.add(d["group"]); eval_text.add(d["text"])
    pcms, res = {}, collections.Counter()
    for d in its:
        ps = d["pcm_set"]
        if ps not in pcms:
            p = Path(ps + ".pcm") if ":" in ps else PD / f"{ps}.pcm"
            pcms[ps] = np.memmap(p, dtype="<i2", mode="r")
        m = pcms[ps]
        res["out_of_range"] += d["offset"] + d["n"] > len(m)
        x = m[d["offset"]: d["offset"] + d["n"]]
        res["silent_clip"] += int(np.abs(x[:: 160]).max() == 0)
        res["unk"] += tok.unk_id in tok.encode(d["text"])
        res["eval_speaker"] += d["group"] in eval_groups
        res["eval_transcript"] += d["text"] in eval_text
        res["bad_duration"] += not 1.0 <= d["n"] / 16000 <= 20.0
        res["clips"] += 1
    out = {"set": name, **dict(res), "hours": round(hours(its), 3), "hours_by_language": by_lang(its),
           "ok": all(res[k] == 0 for k in ("out_of_range", "silent_clip", "unk", "eval_speaker", "eval_transcript",
                                           "bad_duration"))}
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / f"check_{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False), flush=True)
    assert out["ok"], out


# --------------------------------------------------------------------------------------------------------- pilot
def stage_pilot():
    full = jl(PD / "v4_full.jsonl")
    w_hours = sum(hours([d]) * (VAANI_WEIGHT if d["source"].startswith("vaani") else 1) for d in full)
    frac = PILOT_HOURS / w_hours
    strata = collections.defaultdict(list)
    for d in full:
        strata[(d["source"], d["language"])].append(d)
    rng = random.Random(SEED + 1)
    pick = []
    for k in sorted(strata):
        s = strata[k][:]
        rng.shuffle(s)
        target, acc = hours(s) * frac, 0.0
        for d in s:
            if acc >= target:
                break
            pick.append(d); acc += d["n"] / 16000 / 3600
    pick.sort(key=lambda d: (d["source"], d["id"]))
    pilot = [d for d in pick for _ in range(VAANI_WEIGHT if d["source"].startswith("vaani") else 1)]
    wjl(PD / "v4_pilot_2k.jsonl", pilot)
    meta = {"name": "v4_pilot_2k", "index_only": True, "clips": len(pilot), "unique_clips": len(pick),
            "hours": round(hours(pilot), 3), "unique_hours": round(hours(pick), 3), "fraction_of_v4_full": round(frac, 4),
            "vaani_weight": VAANI_WEIGHT, "hours_by_language": by_lang(pilot), "hours_by_source_language": table(pilot),
            "pcm_sets": sorted({d["pcm_set"] for d in pilot}), "script": "scripts/v4_build.py",
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "jsonl_sha256": hashlib.sha256((PD / "v4_pilot_2k.jsonl").read_bytes()).hexdigest()}
    (PD / "v4_pilot_2k.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


W4 = {"vaani": 4, "nisp_hi": 2}  # source prefix -> times listed; everything else once


def stage_weighted(name="v4_full_w4", weights=None):
    """weighted [<name> <vaani_w> <nisp_hi_w>]: v4_full with Vaani / NISP Hindi listed several times."""
    weights = weights or W4
    full = jl(PD / "v4_full.jsonl")
    w = lambda d: next((k for p, k in weights.items() if d["source"].startswith(p)), 1)
    weighted = [d for d in full for _ in range(w(d))]
    wjl(PD / f"{name}.jsonl", weighted)
    tot = hours(weighted)
    by_src = collections.Counter()
    for d in weighted:
        by_src[d["source"]] += d["n"] / 16000 / 3600
    meta = {"created": time.strftime("%Y-%m-%d %H:%M"), "from": "v4_full", "weights": weights, "entries": len(weighted),
            "unique": len(full), "hours": round(tot, 2), "hours_by_language": by_lang(weighted),
            "share_by_source_pct": {k: round(100 * v / tot, 1) for k, v in by_src.most_common()},
            "jsonl_sha256": hashlib.sha256((PD / f"{name}.jsonl").read_bytes()).hexdigest()}
    (PD / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1), flush=True)


def stage_balanced():
    """v4_full_bal (2026-12-17, plan B after the v4_full u7500 check; docs/V4_PLAN_B_DATA.md). From v4_full:
    Vaani x6; NISP Hindi x4; NISP English = every clip of the 52 speakers who also recorded Hindi + a seeded 25 %
    of the other NISP-English speakers (~9.6 h, balanced with NISP Hindi 10 h: the u7500 model wrote NISP Hindi in
    Latin letters because 'NISP voice' meant English 10:1); MUCS: Hindi-labelled clips dropped (Hinglish lectures
    with the English words spelled in Devanagari), a seeded 50 % of the Hinglish clips (23 % of their English words
    are in Devanagari; Vaani Hinglish is 98.5 % consistent); everything else once."""
    full = jl(PD / "v4_full.jsonl")
    nisp_hi_spk = {d["group"] for d in full if d["source"] == "nisp_hi"}
    rnd = random.Random(20261217)
    def w(d):
        s, l = d["source"], d["language"]
        if s.startswith("vaani"):
            return 6
        if s == "nisp_hi":
            return 4
        if s == "en_nisp":
            return 1 if d["group"] in nisp_hi_spk or rnd.random() < 0.25 else 0
        if s == "hien_mucs_v1":
            return 0 if l == "hi" else (1 if rnd.random() < 0.5 else 0) if l == "hi-en" else 1
        return 1
    out = [d for d in full for _ in range(w(d))]
    wjl(PD / "v4_full_bal.jsonl", out)
    tot = hours(out)
    by_src = collections.Counter()
    for d in out:
        by_src[f'{d["source"]}|{d["language"]}'] += d["n"] / 16000 / 3600
    meta = {"created": time.strftime("%Y-%m-%d %H:%M"), "from": "v4_full", "entries": len(out),
            "unique": len({d["id"] for d in out}), "hours": round(tot, 2), "hours_by_language": by_lang(out),
            "hours_by_source_language": {k: round(v, 1) for k, v in by_src.most_common()},
            "jsonl_sha256": hashlib.sha256((PD / "v4_full_bal.jsonl").read_bytes()).hexdigest()}
    (PD / "v4_full_bal.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    st = sys.argv[1]
    if st == "pack":
        stage_pack()
    elif st == "build":
        stage_build()
    elif st == "check":
        stage_check(sys.argv[2])
    elif st == "pilot":
        stage_pilot()
    elif st == "balanced":
        stage_balanced()
    elif st == "weighted":
        if len(sys.argv) > 2:  # plan B (2026-12-17): weighted <name> <vaani_w> <nisp_hi_w>
            stage_weighted(sys.argv[2], {"vaani": int(sys.argv[3]), "nisp_hi": int(sys.argv[4])})
        else:
            stage_weighted()
