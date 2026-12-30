"""V5: unused NPTEL English (ai4bharat/NPTEL, CC BY 4.0), capped at 1.0 h per course INCLUDING the clips already in
training. Audio = the existing packed set D:/STT-60db-data/packed/v1_en_nptel_3h (16 kHz int16, made 2026-12-07); no
download, no new audio files. Writes only experiments/v5/nptel/.
    .venv310gpu/Scripts/python scripts/v5_nptel_select.py

1. candidates: clips of v1_en_nptel_3h NOT in the current training list (experiments/v5/label_scan/scan.jsonl ids)
   and NOT sharing a speaker group or transcript with any eval/test/dev set (EVAL_SETS of scripts/v4_build.py +
   experiments/v5/v5_dev_vaani.jsonl)
2. per course: whole videos (video_id from data/manifests/en_nptel_more.jsonl) in seeded random order (seed 1234,
   sorted video ids shuffled), added while used + selected hours of the course stay <= 1.0 h
3. audio + text checks = the V5 Vaani/CV gates: score() SNR >= 15 dB, activity >= 25 %; v2_pack.qc()
4. label check = the V5 label scan (CTC head of final_u036200, laptop GPU); drop rule for "all other sources" of
   experiments/v5/label_scan/exclude_v5_rule.json: len_ratio < 0.35 or > 2.0
"""
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
V2 = "--v2" in sys.argv   # top-up (owner 2026-12-18): cap counts only clips that PASS the checks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PD = Path("D:/STT-60db-data/packed")
OUT = ROOT / "experiments" / "v5" / "nptel"
CKPT = Path("C:/STT-60db-data-c/checkpoints/v4_full_run1/final_u036200.ckpt")
CAP_H, SEED, SR = 1.0, 1234, 16000
EVAL_SETS = ["v1_val", "v1_val_clean", "v1_test_svarah", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs",
             "v1_test_pilot", "v1_cv27_india_dev", "v1_cv27_hi_test", "pilot_v2_val", "v2_mon_nisp_en",
             "v3_eval_vaani", "v3_eval_nisp"]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TAG = "_v2" if V2 else ""
    assert not (OUT / f"select_rows{TAG}.jsonl").exists(), f"select_rows{TAG}.jsonl exists"
    used = set()
    for l in open(ROOT / "experiments/v5/label_scan/scan.jsonl", encoding="utf-8"):
        i = l.find('"id": "') + 7
        used.add(l[i:l.find('"', i)])
    eg, et = set(), set()
    for n in EVAL_SETS:
        for d in jl(PD / f"{n}.jsonl"):
            eg.add(d["group"]); et.add(d["text"])
    for d in jl(ROOT / "experiments/v5/v5_dev_vaani.jsonl"):
        eg.add(d["group"]); et.add(d["text"])
    vid = {}
    for l in open(ROOT / "data/manifests/en_nptel_more.jsonl", encoding="utf-8"):
        d = json.loads(l); vid[d["id"]] = d["video_id"]
    items = jl(PD / "v1_en_nptel_3h.jsonl")
    pre = Counter()
    used_h, by_video = defaultdict(float), defaultdict(lambda: defaultdict(list))
    for k, it in enumerate(items):
        if it["id"] in used:
            used_h[it["group"]] += it["n"] / SR / 3600; pre["already_in_training"] += 1; continue
        if it["group"] in eg:
            pre["eval_speaker"] += 1; continue
        if it["text"] in et:
            pre["eval_transcript"] += 1; continue
        by_video[it["group"]][vid[it["id"]]].append(k)
    sel, per_course = [], {}
    if V2:   # check every candidate; the cap is applied after the checks
        sel = [k for c in sorted(by_video) for v in sorted(by_video[c]) for k in by_video[c][v]]
    for c in ([] if V2 else sorted(by_video)):
        vids = sorted(by_video[c]); random.Random(SEED).shuffle(vids)
        tot = used_h[c]
        for v in vids:
            h = sum(items[k]["n"] for k in by_video[c][v]) / SR / 3600
            if tot + h <= CAP_H:
                sel += by_video[c][v]; tot += h
        per_course[c] = {"used_h": round(used_h[c], 3), "after_h": round(tot, 3)}
    print(f"pre-filter {dict(pre)}; selected {len(sel)} clips "
          f"{sum(items[k]['n'] for k in sel) / SR / 3600:.2f} h from {sum(1 for c in per_course if per_course[c]['after_h'] > per_course[c]['used_h'])} courses", flush=True)

    # 3. audio/text gates
    import v2_pack as P
    from v5_cv28_pack import score
    from src.data.packed import PackedAudio
    ds = PackedAudio(PD, "v1_en_nptel_3h")
    rows, t0 = [], time.time()
    for j, k in enumerate(sel):
        it = items[k]
        pcm = ds.pcm[it["offset"]: it["offset"] + it["n"]]
        snr, act = score(pcm)
        why = "snr_below_15db" if snr < 15 else "speech_activity_below_25pct" if act < 0.25 else P.qc(np.asarray(pcm), it["text"], "latin")
        rows.append({"k": k, "id": it["id"], "group": it["group"], "video_id": vid[it["id"]], "n": it["n"],
                     "text": it["text"], "raw_text": it["raw_text"], "snr": round(snr, 2), "act": round(act, 3),
                     "decision": why or "ok"})
        if (j + 1) % 2000 == 0:
            print(f"qc {j + 1}/{len(sel)} {time.time() - t0:.0f}s", flush=True)

    # 4. label check (CTC) on the clips that passed
    import torch
    from demo_ui import load
    from src.data.packed import feature_lengths
    from src.decoding.ctc import greedy_ids
    from src.evaluation.metrics import edit_distance
    model, feat, tok, upd = load(CKPT, "cuda")
    ok = sorted((r for r in rows if r["decision"] == "ok"), key=lambda r: r["n"])
    batches, cur = [], []
    for r in ok:
        if cur and (len(cur) + 1) * r["n"] / SR > 240:
            batches.append(cur); cur = []
        cur.append(r)
    if cur:
        batches.append(cur)
    with torch.no_grad():
        for b in batches:
            wavs = [torch.from_numpy(ds.wav(r["k"])) for r in b]
            lens = torch.tensor([len(w) for w in wavs])
            x = torch.zeros(len(b), int(lens.max()))
            for j, w in enumerate(wavs):
                x[j, :len(w)] = w
            with torch.autocast("cuda", dtype=torch.float16):
                logits, ol = model(feat(x.cuda()), feature_lengths(lens).cuda())
            for r, h in zip(b, greedy_ids(logits, ol, 0)):
                hyp = tok.decode(h); ref = r["text"]
                r["len_ratio"] = round(len(hyp.replace(" ", "")) / max(len(ref.replace(" ", "")), 1), 3)
                r["cer"] = round(edit_distance(list(ref), list(hyp)) / max(len(ref), 1), 4)
                r["hyp"] = hyp
                if not 0.35 <= r["len_ratio"] <= 2.0:
                    r["decision"] = "label_mismatch"
    if V2:
        okk = {r["k"] for r in rows if r["decision"] == "ok"}
        for r in rows:
            r["decision_check"] = r["decision"]
        chosen = set()
        for c in sorted(by_video):
            vids = sorted(by_video[c]); random.Random(SEED).shuffle(vids)
            tot = used_h[c]
            for v in vids:
                ks = [k for k in by_video[c][v] if k in okk]
                h = sum(items[k]["n"] for k in ks) / SR / 3600
                if ks and tot + h <= CAP_H:
                    chosen.update(ks); tot += h
            per_course[c] = {"used_h": round(used_h[c], 3), "after_h": round(tot, 3)}
        for r in rows:
            if r["decision"] == "ok" and r["k"] not in chosen:
                r["decision"] = "over_course_cap"
        rows = [r for r in rows if r["decision"] != "over_course_cap"] + [r for r in rows if r["decision"] == "over_course_cap"]
    with open(OUT / f"select_rows{TAG}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hh = lambda L: round(sum(r["n"] for r in L) / SR / 3600, 2)  # noqa: E731
    good = [r for r in rows if r["decision"] == "ok"]
    cg = Counter()
    for r in good:
        cg[r["group"]] += r["n"] / SR / 3600
    S = {"mode": "v2: all candidates checked, cap on passing clips" if V2 else "v1: cap first, then checks",
         "pre_filter": dict(pre), "checked": {"clips": len(rows), "hours": hh(rows)},
         "decisions": dict(Counter(r["decision"] for r in rows).most_common()),
         "rejected_hours": {d: hh([r for r in rows if r["decision"] == d]) for d in set(r["decision"] for r in rows) - {"ok"}},
         "accepted": {"clips": len(good), "hours": hh(good), "courses": len(cg), "videos": len({r["video_id"] for r in good}),
                      "max_new_h_one_course": round(max(cg.values(), default=0), 2),
                      "cer_p50_p95": [round(float(np.percentile([r["cer"] for r in good], q)), 3) for q in (50, 95)] if good else None},
         "nptel_total_after_h": round(sum(used_h.values()) + hh(good), 2),
         "per_course": per_course, "cap_h_incl_used": CAP_H, "seed": SEED, "scan_model_update": upd}
    (OUT / f"select_summary{TAG}.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    if V2:
        S.pop("rejected_hours", None)
        S["rejected_hours_among_checked"] = {d: hh([r for r in rows if r.get("decision_check") == d]) for d in
                                             set(r.get("decision_check") for r in rows) - {"ok"}}
        (OUT / f"select_summary{TAG}.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in S.items() if k != "per_course"}, indent=1))


if __name__ == "__main__":
    main()
