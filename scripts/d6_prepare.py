"""D6 data preparation (owner-approved 2026-12-09: 20-sample review + data preparation ONLY; no training).

Builds, for owner inspection, the D6 training manifest = D4/E2 training set (v1_e2_train_clean) with ~half of the
NPTEL English hours replaced by the same hours of filtered People's Speech (PS), plus a transcript audit of every PS
clip and the PS review gate. Svarah is never read. Nothing in D:/.../packed is written (the packed index-only set is
created only after the owner approves the final manifest: --publish).

Steps
 1 NPTEL: per course, seeded, keep clips until ~50 % of that course's hours -> removed hours H.
 2 PS: from data/ps_candidate_2026-12-09.jsonl (3,519 filtered clips, 110 series): the 20 reviewed clips first
   (ACCEPT -> as is, CORRECT -> owner's corrected_transcript normalized with tn-v1, REJECT -> dropped), then seeded
   round-robin over series until the PS hours reach H (+- one clip).
 3 Review gate (owner rule): if all 20 decisions are filled and REJECT > 25 % -> STOP (pool judged unsuitable).
   If decisions are missing -> DRAFT (manifest marked draft, gate not evaluated).
 4 Transcript audit for every selected PS clip (signal + text, no ASR): duration, SNR, cps, frames/label, starts/ends
   mid-speech, tokenizer <unk>, digits, repeated adjacent words, words seen only once in all 26k PS transcripts
   (possible misspellings / mis-transcriptions), first/last word (often partial - see REVIEW_RULES.md).
Outputs (new files; overwritten only in data/d6/ on re-run):
   data/d6/d6_train_manifest.jsonl   index-only items (each with pcm_set) - the would-be training set
   data/d6/ps_selected_audit.tsv     one row per PS clip
   data/d6/summary.json              hours/clips by language+source, gate status, checks
Usage: .venv310gpu/Scripts/python scripts/d6_prepare.py [--publish]
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ps_review_sheet import edges  # noqa: E402
from src.text.normalize import normalize_for_asr  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SEED, SR = 20261209, 16000
OUT = ROOT / "data/d6"
SET_NAME = "v1_d6_train"


def frames(n):
    f = 0 if n < 400 else (n - 400) // 160 + 1
    for _ in range(2):
        f = (f - 1) // 2 + 1 if f > 0 else 0
    return f


def main():
    publish = "--publish" in sys.argv
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    # ---- base set
    base = [json.loads(l) for l in open(packed / "v1_e2_train_clean.jsonl", encoding="utf-8")]
    for it in base:
        it["pcm_set"] = "v1_e2_train_clean"
    nptel = [it for it in base if it["source"] == "en_nptel"]
    by_course = defaultdict(list)
    for it in nptel:
        by_course[it["group"]].append(it)
    keep_ids, removed_s = set(), 0.0
    for c in sorted(by_course):
        its = sorted(by_course[c], key=lambda x: x["id"]); rng.shuffle(its)
        tot = sum(x["n"] for x in its) / SR
        acc = 0.0
        for x in its:
            if acc < tot / 2:
                keep_ids.add(x["id"]); acc += x["n"] / SR
            else:
                removed_s += x["n"] / SR
    kept_base = [it for it in base if it["source"] != "en_nptel" or it["id"] in keep_ids]
    # ---- PS pool + review
    v1 = {}
    for l in open(packed / "v1_train.jsonl", encoding="utf-8"):
        it = json.loads(l)
        if it["source"] == "en_peoples_speech_v1":
            v1[it["id"]] = it
    cand = [json.loads(l)["id"] for l in open(ROOT / "data/ps_candidate_2026-12-09.jsonl", encoding="utf-8")]
    review = list(csv.DictReader(open(ROOT / "exports/ps_filtered_samples/review.tsv", encoding="utf-8"), delimiter="\t"))
    dec_col = "decision (ACCEPT/REJECT/CORRECT)"
    decisions = {r["clip_id"]: (r[dec_col].strip().upper(), r["corrected_transcript"].strip()) for r in review}
    filled = all(d in ("ACCEPT", "REJECT", "CORRECT") for d, _ in decisions.values())
    bad = [i for i, (d, c) in decisions.items() if d == "CORRECT" and not c]
    n_rej = sum(d == "REJECT" for d, _ in decisions.values())
    gate = ("DRAFT (review decisions missing)" if not filled else
            "STOP: REJECT rate > 25 %" if n_rej / len(decisions) > 0.25 else
            "INCOMPLETE: CORRECT without corrected_transcript" if bad else "PASS")
    selected, ps_s = [], 0.0

    def add(pid, text=None, status="unreviewed"):
        nonlocal ps_s
        it = dict(v1[pid]); it["pcm_set"] = "v1_train"; it["review"] = status
        if text is not None:
            it["text_before_review"] = it["text"]; it["text"] = text
        selected.append(it); ps_s += it["n"] / SR

    for pid, (d, corr) in decisions.items():
        if d == "ACCEPT":
            add(pid, status="ACCEPT")
        elif d == "CORRECT" and corr:
            add(pid, normalize_for_asr(corr), "CORRECT")
    reviewed = set(decisions)
    by_series = defaultdict(list)
    for pid in cand:
        if pid not in reviewed:
            by_series[v1[pid]["group"]].append(pid)
    for s in by_series:
        by_series[s].sort(); rng.shuffle(by_series[s])
    order = sorted(by_series); rng.shuffle(order)
    while ps_s < removed_s:
        progressed = False
        for s in order:
            if by_series[s] and ps_s < removed_s:
                add(by_series[s].pop()); progressed = True
        if not progressed:
            break
    manifest = kept_base + selected
    # ---- PS word frequencies over all PS transcripts (for rare-word flags)
    wc = Counter(w for it in v1.values() for w in it["text"].split())
    pcm = np.memmap(packed / "v1_train.pcm", dtype="<i2", mode="r")
    q = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/ps_quality.jsonl", encoding="utf-8")}
    rows = []
    for it in selected:
        e = edges(np.asarray(pcm[it["offset"]: it["offset"] + it["n"]]))
        ids = tok.encode(it["text"])
        words = it["text"].split()
        need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        rare = [w for w in words if wc[w] <= 1]
        rep = [w for a, w in zip(words, words[1:]) if a == w]
        rows.append({"clip_id": it["id"], "series": it["group"], "review": it["review"], "dur_s": round(it["n"] / SR, 2),
                     "snr_db": q[it["id"]]["snr_db"], "cps": q[it["id"]]["cps"],
                     "frames_per_label": round(frames(it["n"]) / max(need, 1), 3),
                     "starts_mid_speech": e["starts_mid_speech"], "ends_mid_speech": e["ends_mid_speech"],
                     "unk": ids.count(1), "digits": int(any(c.isdigit() for c in it["text"])),
                     "repeated_words": " ".join(rep), "rare_words(seen once in PS)": " ".join(rare),
                     "first_word": words[0] if words else "", "last_word": words[-1] if words else "",
                     "flag": "CHECK" if rare or it["review"] == "CORRECT" else "",
                     "transcript": it["text"]})
    with open(OUT / "ps_selected_audit.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(rows)
    with open(OUT / "d6_train_manifest.jsonl", "w", encoding="utf-8") as f:
        for it in manifest:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    hb = defaultdict(float); cb = Counter()
    for it in manifest:
        hb[f"{it['language']}|{it['source']}"] += it["n"] / SR / 3600; cb[f"{it['language']}|{it['source']}"] += 1
    base_h = defaultdict(float)
    for it in base:
        base_h[it["language"]] += it["n"] / SR / 3600
    new_h = defaultdict(float)
    for it in manifest:
        new_h[it["language"]] += it["n"] / SR / 3600
    # isolation checks
    test_series = set()
    for name in ("v1_val", "v1_val_clean", "v1_test_pilot", "pilot_v2_val", "v1_e1_heldout60", "v1_test_svarah"):
        p = packed / f"{name}.jsonl"
        if p.exists():
            for l in open(p, encoding="utf-8"):
                test_series.add(json.loads(l)["group"])
    summ = {"status": gate if not publish else gate + " (publish requested)", "review_decisions_filled": filled,
            "review_counts": dict(Counter(d for d, _ in decisions.values())),
            "nptel_hours_removed": round(removed_s / 3600, 3), "ps_hours_added": round(ps_s / 3600, 3),
            "ps_clips": len(selected), "ps_series": len({it["group"] for it in selected}),
            "ps_clips_flagged_CHECK": sum(r["flag"] == "CHECK" for r in rows),
            "ps_starts_mid_speech_pct": round(100 * sum(r["starts_mid_speech"] == "yes" for r in rows) / len(rows), 1),
            "ps_ends_mid_speech_pct": round(100 * sum(r["ends_mid_speech"] == "yes" for r in rows) / len(rows), 1),
            "manifest_clips": len(manifest), "manifest_hours": round(sum(it["n"] for it in manifest) / SR / 3600, 3),
            "hours_by_language_base": {k: round(v, 3) for k, v in sorted(base_h.items())},
            "hours_by_language_d6": {k: round(v, 3) for k, v in sorted(new_h.items())},
            "hours_by_source_d6": {k: round(v, 3) for k, v in sorted(hb.items())},
            "clips_by_source_d6": dict(sorted(cb.items())),
            "nptel_courses_base_vs_d6": [len(by_course), len({it["group"] for it in manifest if it["source"] == "en_nptel"})],
            "check_series_overlap_with_val_or_test": len({it["group"] for it in selected} & test_series),
            "check_svarah_items": sum(it["source"] == "en_svarah" for it in manifest),
            "check_duplicate_ids": len(manifest) - len({it["id"] for it in manifest}),
            "check_unk_tokens_ps": sum(r["unk"] for r in rows)}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    if publish:
        assert gate == "PASS", f"refusing to publish: gate = {gate}"
        for ext in (".jsonl", ".meta.json"):
            assert not (packed / f"{SET_NAME}{ext}").exists(), f"{SET_NAME}{ext} exists"
        (packed / f"{SET_NAME}.jsonl").write_text((OUT / "d6_train_manifest.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
        (packed / f"{SET_NAME}.meta.json").write_text(json.dumps({"name": SET_NAME, "index_only": True, "script": "scripts/d6_prepare.py",
                                                                  **summ}, indent=1), encoding="utf-8")
        print("published", SET_NAME)


if __name__ == "__main__":
    main()
