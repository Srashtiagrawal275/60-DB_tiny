"""Model 2 V5: build the ~200-clip human listening sample (read-only on all existing data).

Inputs (never modified):
  D:/STT-60db-data/packed/v4_full_w4.jsonl                       audio location of every original clip
  experiments/v5/model2_cleanup/candidate_train_manifest.jsonl   proposed kept clips (314.84 h)
  experiments/v5/model2_cleanup/audit_trail.jsonl                excluded / relabelled / re-normalised clips
  experiments/v5/model2_cleanup/review_candidates.jsonl          598 clips flagged for a person
  experiments/v5/data_audit/rows.jsonl                           automated audio/transcript flags per clip

Outputs (new directory, refuses to overwrite):
  experiments/v5/listening_validation/
    audio/NNN.wav                 16 kHz mono int16 copies of the selected clips
    review_sheet.csv              the review CSV (reviewer columns blank)
    sample_meta.jsonl             everything known about each clip, incl. model output (UNBLIND, open after review)
    model_evidence_UNBLIND.csv    model hypothesis + CER per clip (open only after the first listening decision)
    sample_summary.json           strata, counts, seed, input checksums

Sampling: fixed seed; strata below; one clip per speaker group across the whole sample; no duplicate
transcript (Shrutilipi: its group is the source shard and only 5 exist, so there: one clip per 500-row block of a shard);
inside every "kept" stratum half the clips are random and half come from the worst-CER quartile,
so both clean and questionable examples are reviewed.
"""
import csv
import hashlib
import json
import random
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PD = Path("D:/STT-60db-data/packed")
CL = ROOT / "experiments/v5/model2_cleanup"
OUT = ROOT / "experiments/v5/listening_validation"
SEED = 20261220
SR = 16000

# (stratum, pool, target count, description)
STRATA = [
    ("mucs_hien_kept_clean", 14, "MUCS Hinglish kept, no automated flag"),
    ("mucs_hien_kept_endclip", 14, "MUCS Hinglish kept although end-clipped (rule: aligned, keep)"),
    ("mucs_hien_excl_absent_words", 8, "MUCS Hinglish excluded: transcript has words absent from audio"),
    ("mucs_hien_excl_misaligned", 4, "MUCS excluded by label scan: misaligned"),
    ("mucs_hien_review_candidate", 6, "MUCS end-clipped + extra words, listed for a person (not applied)"),
    ("mucs_en_relabelled_hien", 16, "MUCS 'English' relabelled to Hinglish"),
    ("mucs_en_kept_en", 10, "MUCS 'English' kept as English"),
    ("mucs_en_excl_ambiguous", 4, "MUCS 'English' excluded as ambiguous"),
    ("shrutilipi_kept_clipped", 16, "Shrutilipi kept although edge-clipped"),
    ("shrutilipi_kept_clean", 6, "Shrutilipi kept, clean"),
    ("shrutilipi_excl_distorted", 6, "Shrutilipi excluded: distorted"),
    ("nptel_kept_clean", 10, "NPTEL kept, clean"),
    ("nptel_kept_clipped", 10, "NPTEL kept although edge-clipped"),
    ("nptel_excl", 6, "NPTEL excluded: misaligned or distorted"),
    ("vaani_hi", 8, "Vaani Hindi kept"),
    ("vaani_hien", 8, "Vaani Hinglish kept"),
    ("vaani_en", 8, "Vaani English kept"),
    ("kathbath", 7, "Kathbath kept"),
    ("nisp", 7, "NISP (en + hi) kept"),
    ("cv", 7, "Common Voice (en cv21/cv27 + hi cv27) kept"),
    ("indicvoices", 4, "IndicVoices kept"),
    ("norm_en", 13, "English spelling normalisation applied (US -> UK)"),
    ("norm_hi", 12, "Hindi spelling normalisation applied (anusvara -> chandrabindu)"),
]


def jl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stratum_of_kept(d):
    s, r = d["source"], " ".join(d["reasons"])
    if d["text_norm"] != d["text_orig"]:
        a, b = d["text_orig"].split(), d["text_norm"].split()
        changed = [w for w, v in zip(a, b) if w != v] if len(a) == len(b) else b
        return "norm_hi" if any("\u0900" <= ch <= "\u097f" for w in changed for ch in w) else "norm_en"
    if s == "hien_mucs_v1":
        if "relabel_hinglish" in r: return "mucs_en_relabelled_hien"
        if "english_confirmed" in r: return "mucs_en_kept_en"
        if "end_clipped" in r: return "mucs_hien_kept_endclip"
        return "mucs_hien_kept_clean"
    if s == "hi_shrutilipi_v1":
        return "shrutilipi_kept_clipped" if "clipped_edge" in r else "shrutilipi_kept_clean"
    if s == "en_nptel":
        return "nptel_kept_clipped" if "clipped_edge" in r else "nptel_kept_clean"
    return {"vaani_hi": "vaani_hi", "vaani_hi-en": "vaani_hien", "vaani_en": "vaani_en", "hi_kathbath": "kathbath",
            "en_nisp": "nisp", "nisp_hi": "nisp", "en_cv21_india": "cv", "en_cv27_india": "cv", "hi_cv27": "cv",
            "hi_indicvoices": "indicvoices"}.get(s)


def stratum_of_excluded(d):
    r = " ".join(d["reasons"])
    if "leak:" in r or "length_mismatch" in r: return None  # eval-overlap / length rules are not listening questions
    s = d["source"]
    if s == "hien_mucs_v1":
        if "words_absent_from_audio" in r: return "mucs_hien_excl_absent_words"
        if "mucs_misaligned" in r: return "mucs_hien_excl_misaligned"
        if "mucs_en:ambiguous" in r: return "mucs_en_excl_ambiguous"
        return None
    if s == "hi_shrutilipi_v1" and "distorted" in r: return "shrutilipi_excl_distorted"
    if s == "en_nptel": return "nptel_excl"
    return None


def flags_text(a):
    if not a: return ""
    f = []
    if a.get("start_cut"): f.append("start_cut")
    if a.get("end_cut"): f.append("end_cut")
    if a.get("extra_words_in_transcript"): f.append("extra_words")
    if a.get("speech_missing_from_transcript"): f.append("speech_missing")
    if (a.get("clip") or 0) > 0.001: f.append(f"digital_clipping={a['clip']:.4f}")
    if a.get("snr") is not None and a["snr"] < 15: f.append(f"low_snr={a['snr']}")
    if a.get("label_issue"): f.append(f"label_issue={a['label_issue']}")
    if a.get("dup_text_same_speaker"): f.append("dup_text_same_speaker")
    return ";".join(f) or "none"


def main():
    assert not OUT.exists() or not any(OUT.iterdir()), f"{OUT} is not empty; refusing to overwrite"
    rng = random.Random(SEED)
    inputs = [PD / "v4_full_w4.jsonl", CL / "candidate_train_manifest.jsonl", CL / "audit_trail.jsonl",
              CL / "review_candidates.jsonl", ROOT / "experiments/v5/data_audit/rows.jsonl",
              ROOT / "experiments/v5/label_scan/scan.jsonl"]
    in_sha_before = {str(p): sha(p) for p in inputs}

    loc = {}
    for d in jl(PD / "v4_full_w4.jsonl"):
        loc.setdefault(d["id"], d)
    aud = {d["id"]: d for d in jl(ROOT / "experiments/v5/data_audit/rows.jsonl")}
    scan = {}
    for d in jl(ROOT / "experiments/v5/label_scan/scan.jsonl"):
        scan[d["id"]] = d
    trail = {d["id"]: d for d in jl(CL / "audit_trail.jsonl")}

    pools = {s[0]: [] for s in STRATA}
    for d in jl(CL / "candidate_train_manifest.jsonl"):
        st = stratum_of_kept(d)
        if st: pools[st].append({**d, "proposed_decision": "keep"})
    for d in trail.values():
        if d["decision"] == "keep": continue
        st = stratum_of_excluded(d)
        if st and d["id"] in loc:
            pools[st].append({**loc[d["id"]], **d, "proposed_decision": "exclude"})
    for d in jl(CL / "review_candidates.jsonl"):
        if d["id"] in loc:
            base = loc[d["id"]]
            pools["mucs_hien_review_candidate"].append(
                {**base, "language_orig": base["language"], "text_orig": base["text"], "text_norm": base["text"],
                 "reasons": [d["why"]], "proposed_decision": "needs_person"})

    def cer(d):
        e = aud.get(d["id"]) or {}
        return e.get("cer") if e.get("cer") is not None else (scan.get(d["id"]) or {}).get("cer", 0) or 0

    used_groups, used_texts, chosen = set(), set(), []
    for st, k, desc in STRATA:
        pool = sorted(pools[st], key=lambda d: d["id"])
        rng.shuffle(pool)
        if st.startswith(("mucs_en_excl", "mucs_hien_excl", "shrutilipi_excl", "nptel_excl", "mucs_hien_review")):
            plan = [(pool, k)]
        else:  # kept: half random, half from the worst-CER quartile (questionable but kept)
            q = sorted(pool, key=cer, reverse=True)[:max(1, len(pool) // 4)]
            rng.shuffle(q)
            plan = [(q, k // 2), (pool, k - k // 2)]
        got = []
        for src, n in plan:
            take = 0
            for d in src:
                if take >= n: break
                g, t = d.get("group") or d["id"], d.get("text_orig") or d.get("text")
                if d["source"] == "hi_shrutilipi_v1":  # group = source shard and only 5 exist: one clip per 500-row block
                    shard, row = d["id"].rsplit(":", 1)
                    g = f"{shard}:block{int(row) // 500}"
                if g in used_groups or t in used_texts or d["id"] in {c["id"] for c in got}: continue
                used_groups.add(g); used_texts.add(t); got.append({**d, "stratum": st, "stratum_desc": desc,
                                                                   "pick": "worst_cer_quartile" if src is not pool else "random"})
                take += 1
        if len(got) < k:
            print(f"WARNING {st}: only {len(got)}/{k} (pool {len(pool)})")
        chosen += got

    (OUT / "audio").mkdir(parents=True, exist_ok=False)
    pcms = {}
    rows, metas, unblind = [], [], []
    for i, d in enumerate(chosen, 1):
        src = loc.get(d["id"], d)
        ps = src["pcm_set"]
        p = Path(ps) if ":" in ps else PD / ps
        if ps not in pcms:
            pcms[ps] = np.memmap(str(p) + ".pcm", dtype="<i2", mode="r")
        x = np.array(pcms[ps][src["offset"]: src["offset"] + src["n"]])
        wp = OUT / "audio" / f"{i:03d}.wav"
        with wave.open(str(wp), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(x.tobytes())
        a = aud.get(d["id"]) or {}
        s = scan.get(d["id"]) or {}
        t_orig = d.get("text_orig") or src["text"]
        t_norm = d.get("text_norm") or t_orig
        rows.append({
            "n": f"{i:03d}", "clip_id": d["id"], "stratum": d["stratum"], "source": d["source"],
            "audio_path": f"audio/{i:03d}.wav", "duration_s": round(src["n"] / SR, 2),
            "proposed_language": d.get("language"), "original_language": d.get("language_orig", src["language"]),
            "original_transcript": t_orig, "normalised_transcript": t_norm,
            "normalisation_changed": "yes" if t_norm != t_orig else "no",
            "proposed_decision": d["proposed_decision"],
            "reason_for_inclusion": f"{d['stratum_desc']} [{d['pick']}]",
            "cleanup_reasons": " | ".join(d.get("reasons") or []),
            "quality_flags": flags_text(a),
            "transcript_correct": "", "language_label_correct": "", "script_correct": "", "start_clipped": "",
            "end_clipped": "", "distortion": "", "normalisation_correct": "", "reviewer_decision": "",
            "reviewer_comments": "", "reviewer": "", "reviewed_at": "",
        })
        heard = (d.get("evidence") or {}).get("heard") or d.get("heard") or s.get("hyp") or s.get("heard") or ""
        unblind.append({"n": f"{i:03d}", "clip_id": d["id"], "model_heard": heard, "cer": cer(d),
                        "len_ratio": a.get("len_ratio"), "snr": a.get("snr"), "clip_frac": a.get("clip")})
        metas.append({**{k: v for k, v in d.items() if k not in ("stratum_desc",)}, "n": f"{i:03d}",
                      "audit": a, "model_heard": heard})

    with open(OUT / "review_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(OUT / "model_evidence_UNBLIND.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(unblind[0])); w.writeheader(); w.writerows(unblind)
    with open(OUT / "sample_meta.jsonl", "w", encoding="utf-8") as f:
        for m in metas: f.write(json.dumps(m, ensure_ascii=False) + "\n")

    in_sha_after = {str(p): sha(p) for p in inputs}
    assert in_sha_before == in_sha_after, "an input file changed during sampling"
    from collections import Counter
    summ = {"seed": SEED, "clips": len(rows), "audio_s": round(sum(r["duration_s"] for r in rows), 1),
            "speaker_groups": len({m.get("group") for m in metas}),
            "by_stratum": {st: {"target": k, "got": sum(r["stratum"] == st for r in rows),
                                "pool": len(pools[st])} for st, k, _ in STRATA},
            "by_source": dict(Counter(r["source"] for r in rows)),
            "by_proposed_decision": dict(Counter(r["proposed_decision"] for r in rows)),
            "inputs_sha256_unchanged": in_sha_after}
    (OUT / "sample_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "inputs_sha256_unchanged"}, indent=1))


if __name__ == "__main__":
    main()
