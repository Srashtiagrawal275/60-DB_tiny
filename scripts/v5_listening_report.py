"""Model 2 V5: turn the human listening review into docs/MODEL2_V5_HUMAN_LISTENING_VALIDATION.md.

    python scripts/v5_listening_report.py [--dir experiments/v5/listening_validation]

Reads review_sheet.csv (+ sample_summary.json). Writes only the report doc. It never changes the manifest:
any rule change it suggests is advisory and needs owner approval.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/MODEL2_V5_HUMAN_LISTENING_VALIDATION.md"
DECS = ["accept", "reject", "needs_correction", "second_review"]


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def rate(k, n):
    if n == 0: return "n/a (0 answered)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = **{100 * k / n:.1f} %** (95 % CI {100 * lo:.0f}–{100 * hi:.0f} %)"


def binary(rows, col, yes="yes", no=("no",)):
    ans = [r for r in rows if r[col] in (yes,) + tuple(no)]
    return sum(r[col] in no for r in ans), len(ans), sum(r[col] == "unsure" for r in rows)


def detector(rows, flag, col):
    m = Counter()
    for r in rows:
        if r[col] not in ("yes", "no"): continue
        m[(flag in r["quality_flags"].split(";"), r[col] == "yes")] += 1
    tp, fp, fn, tn = m[(True, True)], m[(True, False)], m[(False, True)], m[(False, False)]
    n = tp + fp + fn + tn
    f = lambda a, b: f"{100 * a / b:.0f} %" if b else "n/a"
    return (f"| {flag} | {n} | {tp} | {fp} | {fn} | {tn} | {f(tp + tn, n)} | {f(tp, tp + fp)} | {f(tp, tp + fn)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "experiments/v5/listening_validation"))
    a = ap.parse_args()
    D = Path(a.dir)
    with open(D / "review_sheet.csv", encoding="utf-8-sig", newline="") as f:
        allrows = list(csv.DictReader(f))
    summ = json.loads((D / "sample_summary.json").read_text(encoding="utf-8"))
    R = [r for r in allrows if r["reviewer_decision"]]
    L = []
    w = L.append
    w("# Model 2 V5: human listening validation of the cleaned dataset")
    w("")
    status = "COMPLETE" if len(R) == len(allrows) else ("NOT STARTED" if not R else "IN PROGRESS")
    w(f"**Status: {status}. {len(R)} of {len(allrows)} sampled clips reviewed.** "
      "The 314.84 h / 181,525-clip cleaned dataset (`experiments/v5/model2_cleanup/candidate_train_manifest.jsonl`) "
      "stays a **candidate**. Nothing in this review changes the manifest, audio, transcripts, labels, model or "
      "checkpoints; any rule change below is a suggestion that needs explicit owner approval. "
      "The additional 383.7 h of new Vaani and English data are **not** covered here and need their own audit.")
    w("")
    w("## 1. Sample and method")
    w("")
    w(f"- {summ['clips']} clips, {summ['audio_s'] / 60:.1f} min of audio, fixed seed {summ['seed']}; "
      f"{summ['speaker_groups']} distinct speaker groups. One clip per speaker group and no repeated transcript; "
      "Shrutilipi's group field is its source shard and only 5 exist, so there the limit is one clip per 500-row block "
      "of a shard (speaker diversity for Shrutilipi is therefore limited and unknown).")
    w("- Inside each *kept* stratum, half the clips are random and half come from the worst-CER quartile (questionable "
      "but kept). Only the random half is used for the dataset-level estimate in section 8.")
    w("- Built by `scripts/v5_listening_sample.py`; reviewed with `scripts/v5_listening_review.py` "
      "(local page; model output, automated flags, the proposed decision and the stratum are hidden until the "
      "reviewer saves the first decision; clips shown in shuffled order). Report: `scripts/v5_listening_report.py`.")
    w("- Files: `experiments/v5/listening_validation/` (`review_sheet.csv`, `audio/`, `model_evidence_UNBLIND.csv`, "
      "`review_log.jsonl`).")
    w("")
    w("| Stratum | Pool (clips) | Sampled |")
    w("|---|---|---|")
    for st, v in summ["by_stratum"].items():
        w(f"| {st} | {v['pool']:,} | {v['got']} |")
    w("")
    if not R:
        w("## Results")
        w("")
        w("No clips have been reviewed yet. To review: `python scripts/v5_listening_review.py`, open "
          "http://127.0.0.1:7870, then re-run `python scripts/v5_listening_report.py` to fill in the results.")
        DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
        print(f"wrote {DOC} (pending)")
        return

    dec = Counter(r["reviewer_decision"] for r in R)
    w("## 2. Decisions")
    w("")
    w("| Accept | Reject | Needs correction | Needs second review | Reviewed |")
    w("|---|---|---|---|---|")
    w(f"| {dec['accept']} | {dec['reject']} | {dec['needs_correction']} | {dec['second_review']} | {len(R)} |")
    w(f"\nReviewers: {', '.join(sorted({r['reviewer'] for r in R}))}.")
    w("")
    w("## 3. Source-wise results")
    w("")
    w("| Source | Reviewed | Accept | Reject | Needs corr. | 2nd review | Transcript wrong | Minor errors |")
    w("|---|---|---|---|---|---|---|---|")
    bys = defaultdict(list)
    for r in R: bys[r["source"]].append(r)
    for s, rs in sorted(bys.items()):
        c = Counter(r["reviewer_decision"] for r in rs); t = Counter(r["transcript_correct"] for r in rs)
        w(f"| {s} | {len(rs)} | {c['accept']} | {c['reject']} | {c['needs_correction']} | {c['second_review']} | "
          f"{t['no']} | {t['minor_errors']} |")
    w("")
    w("## 4. Error rates (all reviewed clips; 'unsure' answers left out of the denominator)")
    w("")
    k, n, u = binary(R, "transcript_correct", no=("no",))
    k2, n2, _ = binary(R, "transcript_correct", no=("no", "minor_errors"))
    n2 = sum(r["transcript_correct"] in ("yes", "no", "minor_errors") for r in R)
    w(f"- **Transcript mismatch (clearly wrong):** {rate(k, n2)}; unsure {u}.")
    w(f"- Transcript wrong **or** minor errors: {rate(k2, n2)}.")
    k, n, u = binary(R, "language_label_correct")
    w(f"- **Language-label error:** {rate(k, n)}; unsure {u}.")
    rel = [r for r in R if r["stratum"] == "mucs_en_relabelled_hien"]
    k, n, _ = binary(rel, "language_label_correct")
    w(f"  - of which MUCS 'English' relabelled to Hinglish: {rate(k, n)}.")
    k, n, u = binary(R, "script_correct")
    w(f"- **Script error:** {rate(k, n)}; unsure {u}.")
    nrm = [r for r in R if r["normalisation_changed"] == "yes"]
    k, n, u = binary(nrm, "normalisation_correct")
    w(f"- **Normalisation error** (clips whose spelling was changed): {rate(k, n)}; unsure {u}.")
    for st in ("norm_en", "norm_hi"):
        k, n, _ = binary([r for r in nrm if r["stratum"] == st], "normalisation_correct")
        w(f"  - {st}: {rate(k, n)}.")
    w("")
    w("## 5. Clipping and distortion detectors vs the listener")
    w("")
    w("| Detector flag | Answered | TP | FP | FN | TN | Accuracy | Precision | Recall |")
    w("|---|---|---|---|---|---|---|---|---|")
    w(detector(R, "start_cut", "start_clipped"))
    w(detector(R, "end_cut", "end_clipped"))
    for r in R:
        r["_dist"] = "yes" if r["distortion"] in ("mild", "severe") else ("no" if r["distortion"] == "none" else "")
        r["_sev"] = "yes" if r["distortion"] == "severe" else ("no" if r["distortion"] in ("none", "mild") else "")
    m = Counter(); ms = Counter()
    for r in R:
        flagged = "digital_clipping" in r["quality_flags"] or "distorted" in r["cleanup_reasons"]
        if r["_dist"]: m[(flagged, r["_dist"] == "yes")] += 1
        if r["_sev"]: ms[(flagged, r["_sev"] == "yes")] += 1
    for name, mm in (("distortion (any)", m), ("distortion (severe)", ms)):
        tp, fp, fn, tn = mm[(True, True)], mm[(True, False)], mm[(False, True)], mm[(False, False)]
        nn = tp + fp + fn + tn
        f = lambda a_, b_: f"{100 * a_ / b_:.0f} %" if b_ else "n/a"
        w(f"| {name} | {nn} | {tp} | {fp} | {fn} | {tn} | {f(tp + tn, nn)} | {f(tp, tp + fp)} | {f(tp, tp + fn)} |")
    w("\nTP = detector flagged and listener heard it; FP = flagged but listener did not; FN = missed by the detector.")
    w("")
    w("## 6. Does each cleanup rule agree with the listener?")
    w("")
    w("Agreement: proposal *keep* vs listener *accept*, proposal *exclude* vs listener *reject*. "
      "'Needs correction' counts as not usable as-is; 'second review' is left out. A rule is marked "
      "**REVIEW RULE** when disagreement is at least 25 % with at least 4 decided clips.")
    w("")
    w("| Stratum | Proposal | Decided | Agree | Disagree | Disagreement | Flag |")
    w("|---|---|---|---|---|---|---|")
    flagged_rules = []
    by = defaultdict(list)
    for r in R: by[r["stratum"]].append(r)
    for st in summ["by_stratum"]:
        rs = [r for r in by.get(st, []) if r["reviewer_decision"] != "second_review"]
        if not rs: continue
        prop = rs[0]["proposed_decision"]
        if prop == "keep": agree = sum(r["reviewer_decision"] == "accept" for r in rs)
        elif prop == "exclude": agree = sum(r["reviewer_decision"] in ("reject", "needs_correction") for r in rs)
        else: agree = sum(r["reviewer_decision"] != "accept" for r in rs)  # needs_person: listing for a person was right
        dis = len(rs) - agree
        flag = "**REVIEW RULE**" if len(rs) >= 4 and dis / len(rs) >= 0.25 else ""
        if flag: flagged_rules.append((st, prop, dis, len(rs)))
        w(f"| {st} | {prop} | {len(rs)} | {agree} | {dis} | {100 * dis / len(rs):.0f} % | {flag} |")
    w("")
    w("## 7. Should the cleanup rules change?")
    w("")
    if not flagged_rules:
        w("No rule crossed the 25 % disagreement threshold. On this sample the proposed rules hold; "
          "the small per-stratum counts mean this is evidence, not proof (see the confidence intervals above).")
    else:
        w("These rules disagree with the listener often enough to revisit (**suggestions only; nothing applied**):")
        w("")
        for st, prop, dis, n in flagged_rules:
            lo, hi = wilson(dis, n)
            w(f"- `{st}` (proposal: {prop}): {dis}/{n} disagree (95 % CI {100 * lo:.0f}–{100 * hi:.0f} %).")
    w("")
    w("## 8. Rough dataset-level estimate (random picks in kept strata only, weighted by stratum size)")
    w("")
    tot_pool = tot_bad = 0.0
    for st, v in summ["by_stratum"].items():
        rs = [r for r in by.get(st, []) if r["proposed_decision"] == "keep" and "[random]" in r["reason_for_inclusion"]
              and r["reviewer_decision"] != "second_review"]
        if not rs: continue
        bad = sum(r["reviewer_decision"] in ("reject", "needs_correction") for r in rs) / len(rs)
        tot_pool += v["pool"]; tot_bad += v["pool"] * bad
    if tot_pool:
        w(f"Estimated share of the kept clips a listener would not accept as-is: **{100 * tot_bad / tot_pool:.1f} %** "
          "(clip-weighted; very small per-stratum samples, so treat it as indicative only).")
    w("")
    w("## 9. Clips rejected or needing correction / second review")
    w("")
    w("| # | Clip | Stratum | Decision | Comment |")
    w("|---|---|---|---|---|")
    for r in R:
        if r["reviewer_decision"] != "accept":
            c = r["reviewer_comments"].replace("|", "/").replace("\n", " ")
            w(f"| {r['n']} | `{r['clip_id']}` | {r['stratum']} | {r['reviewer_decision']} | {c} |")
    w("")
    w("## 10. Approval boundary")
    w("")
    w("The manifest is unchanged. Approving the dataset, or changing any rule above, needs an explicit owner "
      "decision; after that a new manifest would be written to a new file, never over the candidate.")
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {DOC}: {len(R)}/{len(allrows)} reviewed")


if __name__ == "__main__":
    main()
