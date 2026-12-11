"""People's Speech quality filtering + 20-sample export (owner-approved 2026-12-09; NO training, NO packed set).

Purpose: candidate second English TRAINING source for D6 (D7 showed the model's English = NPTEL source detector).
Input : the 26,131 en_peoples_speech_v1 clips already in packed v1_train (102.75 h, 220 series; 0 series overlap with
        any validation/test set - checked). Audio is read from v1_train.pcm (read-only).
Scores per clip (signal + text, no ASR model):
  snr_db, active_frac, dsil_frac       same code as scripts/iv_quality_score.py (v2)
  clip_frac                            share of samples at |x| >= 0.999 full scale
  cps                                  transcript chars (no spaces) per second of active audio
  fpl                                  CTC frames per needed label ((tokens + adjacent repeats) vs 4x-subsampled frames)
  unk / digits / tag                   tokenizer <unk>, digits, bracket/angle tags in the raw transcript
Rule (fixed BEFORE looking at the result; ranges matched to NPTEL as measured in data/audit/clip_audit.jsonl:
NPTEL snr median 35.6 dB, cps p10-p90 12.5-21.2, active p10 0.53, fpl p10 1.26):
  1 <= dur <= 20 s, snr_db >= 35, 10 <= cps <= 24, active_frac >= 0.5, dsil_frac <= 0.1, clip_frac <= 0.001,
  fpl >= 1.3, unk == 0, no tags; at most 1,800 s per series (seeded) to keep series variety.
Outputs (new files only):
  data/ps_quality.jsonl                one line per clip with all scores + pass/fail reasons
  data/ps_candidate_2026-12-09.jsonl   ids of clips passing the rule (candidate only; not a dataset)
  exports/ps_filtered_samples/         20 kept clips (one per series, spread over the SNR range) + index.tsv
Usage: .venv310gpu/Scripts/python scripts/ps_quality_filter.py
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from iv_quality_score import score  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SR, SEED = 16000, 20261209
SNR_MIN, CPS, ACT_MIN, DSIL_MAX, CLIP_MAX, FPL_MIN, DUR, SERIES_CAP_S = 35.0, (10.0, 24.0), 0.5, 0.1, 0.001, 1.3, (1.0, 20.0), 1800.0


def frames(n):
    f = 0 if n < 400 else (n - 400) // 160 + 1
    for _ in range(2):
        f = (f - 1) // 2 + 1 if f > 0 else 0
    return f


def reasons(q):
    r = []
    if not DUR[0] <= q["dur"] <= DUR[1]: r.append("duration")
    if q["snr_db"] < SNR_MIN: r.append("snr")
    if not CPS[0] <= q["cps"] <= CPS[1]: r.append("cps")
    if q["active_frac"] < ACT_MIN: r.append("active")
    if q["dsil_frac"] > DSIL_MAX: r.append("digital_silence")
    if q["clip_frac"] > CLIP_MAX: r.append("clipping")
    if q["fpl"] < FPL_MIN: r.append("ctc_tight")
    if q["unk"]: r.append("unk")
    if q["tag"]: r.append("tag")
    return r


def main():
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    out_q, out_c, ex = ROOT / "data/ps_quality.jsonl", ROOT / "data/ps_candidate_2026-12-09.jsonl", ROOT / "exports/ps_filtered_samples"
    for p in (out_q, out_c, ex):
        assert not p.exists(), f"{p} exists; refusing to overwrite"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    pcm = np.memmap(d / "v1_train.pcm", dtype="<i2", mode="r")
    items, Q = {}, {}
    with open(out_q, "w", encoding="utf-8") as fq:
        for k, line in enumerate(open(d / "v1_train.jsonl", encoding="utf-8")):
            it = json.loads(line)
            if it["source"] != "en_peoples_speech_v1":
                continue
            x = np.asarray(pcm[it["offset"]: it["offset"] + it["n"]])
            snr, act, floor, dsil, _ = score(x)
            dur = it["n"] / SR
            ids = tok.encode(it["text"])
            need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            raw = it.get("raw_text", it["text"])
            q = {"id": it["id"], "group": it["group"], "dur": round(dur, 3), "snr_db": round(snr, 2),
                 "active_frac": round(act, 3), "dsil_frac": round(dsil, 3),
                 "clip_frac": round(float((np.abs(x.astype(np.int32)) >= 32735).mean()), 5),
                 "cps": round(len(it["text"].replace(" ", "")) / max(dur * act, 0.1), 2),
                 "fpl": round(frames(it["n"]) / max(need, 1), 3), "unk": ids.count(1),
                 "digits": any(c.isdigit() for c in it["text"]), "tag": any(c in raw for c in "[]<>{}")}
            q["fail"] = reasons(q)
            Q[it["id"]] = q
            items[it["id"]] = it
            fq.write(json.dumps(q, ensure_ascii=False) + "\n")
            if len(Q) % 5000 == 0:
                print(len(Q), flush=True)
    # selection with per-series cap
    rng = random.Random(SEED)
    by_series = defaultdict(list)
    for i, q in Q.items():
        if not q["fail"]:
            by_series[q["group"]].append(i)
    kept = []
    for s in sorted(by_series):
        ids = sorted(by_series[s]); rng.shuffle(ids)
        tot = 0.0
        for i in ids:
            if tot >= SERIES_CAP_S:
                break
            kept.append(i); tot += Q[i]["dur"]
    kept.sort()
    with open(out_c, "w", encoding="utf-8") as fc:
        for i in kept:
            fc.write(json.dumps({"id": i, "group": Q[i]["group"], "dur": Q[i]["dur"]}) + "\n")
    # summary
    fails = Counter(r for q in Q.values() for r in q["fail"])
    only = Counter(q["fail"][0] for q in Q.values() if len(q["fail"]) == 1)
    passing = [i for i, q in Q.items() if not q["fail"]]
    summ = {"clips_scored": len(Q), "hours_scored": round(sum(q["dur"] for q in Q.values()) / 3600, 2),
            "series_scored": len({q["group"] for q in Q.values()}),
            "pass_rule_clips": len(passing), "pass_rule_hours": round(sum(Q[i]["dur"] for i in passing) / 3600, 2),
            "kept_after_series_cap_clips": len(kept), "kept_hours": round(sum(Q[i]["dur"] for i in kept) / 3600, 2),
            "kept_series": len({Q[i]["group"] for i in kept}), "fail_reason_counts": dict(fails.most_common()),
            "sole_fail_reason_counts": dict(only.most_common()),
            "median_snr_scored": float(np.median([q["snr_db"] for q in Q.values()])),
            "kept_digits_pct": round(100 * sum(Q[i]["digits"] for i in kept) / max(len(kept), 1), 2)}
    print(json.dumps(summ, indent=1), flush=True)
    # 20 samples: one per series, spread over the SNR range of kept clips
    ex.mkdir(parents=True)
    per_series = {}
    for i in kept:
        per_series.setdefault(Q[i]["group"], []).append(i)
    series = sorted(per_series); rng.shuffle(series)
    cand = [rng.choice(per_series[s]) for s in series]
    cand.sort(key=lambda i: Q[i]["snr_db"])
    pick = [cand[int(k * (len(cand) - 1) / 19)] for k in range(20)] if len(cand) >= 20 else cand
    with open(ex / "index.tsv", "w", encoding="utf-8") as ft:
        ft.write("n\tclip_id\taudio_file\tseries\tdur_s\tsnr_db\tcps\tframes_per_label\ttranscript\tok(y/n)\tnotes\n")
        for n, i in enumerate(pick, 1):
            it, q = items[i], Q[i]
            fn = f"ps_{n:02d}_snr{int(q['snr_db'])}.wav"
            sf.write(ex / fn, np.asarray(pcm[it["offset"]: it["offset"] + it["n"]]).astype(np.int16), SR, subtype="PCM_16")
            ft.write(f"{n}\t{i}\t{fn}\t{q['group']}\t{q['dur']}\t{q['snr_db']}\t{q['cps']}\t{q['fpl']}\t{it['text']}\t\t\n")
    (ex / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("exported", len(pick), "samples to", ex)


if __name__ == "__main__":
    main()
