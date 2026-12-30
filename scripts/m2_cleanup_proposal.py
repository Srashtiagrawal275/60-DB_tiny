"""Model 2 dataset cleanup PROPOSAL (read-only on all existing data; owner task 2026-12-19).
Input  : D:/STT-60db-data/packed/v4_full_w4.jsonl (the ~338 h Model 2 training list; 195,006 unique clips)
         experiments/v5/label_scan/{scan.jsonl, exclude_v5.jsonl}   (final_u036200 CTC hypothesis per clip)
         experiments/v5/data_audit/rows.jsonl                       (audio + transcript audit per clip)
Output (new directory, refuses to overwrite): experiments/v5/model2_cleanup/
  candidate_train_manifest.jsonl   one row per KEPT unique clip: original fields untouched + language (proposed),
                                   language_orig, text_orig (= current training text), text_norm (policy tn-v2-proposal),
                                   decision, reasons
  audit_trail.jsonl                one row per clip that is EXCLUDED, RELABELLED or whose text_norm differs from text,
                                   with the evidence used
  review_candidates.jsonl          clips where a correction MIGHT be possible but evidence is not reliable (not applied)
  normalisation_policy.json        the exact text rules and word maps
  summary.json                     all tables used by docs/MODEL2_DATASET_CLEANUP_PROPOSAL.md
Nothing here invents transcript words, rewrites audio, touches checkpoints or starts training.
    .venv/Scripts/python scripts/m2_cleanup_proposal.py
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PD = Path("D:/STT-60db-data/packed")
OUT = ROOT / "experiments" / "v5" / "model2_cleanup"
SR = 16000
DEV = re.compile(r"[\u0900-\u097F]")
LAT = re.compile(r"[a-z]")
EVAL_SETS = ["v1_val", "v1_val_clean", "v1_test_svarah", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs",
             "v1_test_pilot", "v1_cv27_india_dev", "v1_cv27_hi_test", "pilot_v2_val", "v2_mon_nisp_en",
             "v3_eval_vaani", "v3_eval_nisp"]

# ------------------------------------------------------------------ text normalisation policy (tn-v2-proposal)
EN_MAP = {  # American -> British (Indian standard English). 'check' (verb) vs 'cheque' deliberately NOT mapped.
    "color": "colour", "colors": "colours", "colored": "coloured", "colorful": "colourful", "center": "centre",
    "centers": "centres", "favorite": "favourite", "favorites": "favourites", "theater": "theatre", "gray": "grey",
    "labor": "labour", "honor": "honour", "behavior": "behaviour", "neighbor": "neighbour", "neighbors": "neighbours",
    "neighborhood": "neighbourhood", "traveling": "travelling", "traveled": "travelled", "realize": "realise",
    "realized": "realised", "organize": "organise", "organized": "organised", "organization": "organisation",
    "jewelry": "jewellery", "airplane": "aeroplane", "tire": None, "meter": None, "program": None}
EN_MAP = {k: v for k, v in EN_MAP.items() if v}   # tire/meter/program are ambiguous (other meanings): left as written
HI_CHANDRABINDU = {  # anusvara -> chandrabindu, only these whole words (standard spelling, no upper vowel sign)
    "यहां": "यहाँ", "वहां": "वहाँ", "कहां": "कहाँ", "जहां": "जहाँ", "हां": "हाँ", "मां": "माँ", "गांव": "गाँव",
    "पांच": "पाँच", "आंख": "आँख", "आंखें": "आँखें", "मुंह": "मुँह", "सांस": "साँस", "चांद": "चाँद", "दांत": "दाँत",
    "पहुंच": "पहुँच", "पहुंचा": "पहुँचा", "पहुंचे": "पहुँचे", "ऊंचा": "ऊँचा", "ऊंची": "ऊँची", "अंधेरा": "अँधेरा",
    "बांध": "बाँध", "जाएं": "जाएँ", "आएं": "आएँ", "गांवों": "गाँवों"}
UPPER_SIGNS = set("\u093f\u0940\u0947\u0948\u094b\u094c\u0902")  # vowel signs drawn above the line (+ anusvara)
NUKTA_OK = set("कखगजडढफय")                                         # bases that take a nukta in Hindi


def norm_word(w):
    if LAT.search(w) and not DEV.search(w):
        return EN_MAP.get(w, w)
    w = HI_CHANDRABINDU.get(w, w)
    out = []
    for i, ch in enumerate(w):
        if ch == "\u093c" and (i == 0 or w[i - 1] not in NUKTA_OK):
            continue                                              # nukta on a letter that cannot carry one: typo
        if ch == "\u0901" and i > 0 and (w[i - 1] in UPPER_SIGNS):
            ch = "\u0902"                                        # chandrabindu with an upper vowel sign -> anusvara
        out.append(ch)
    return "".join(out)


def text_norm(t):
    t = unicodedata.normalize("NFC", t)
    return " ".join(norm_word(w) for w in t.split())


def script(t):
    d, l = len(DEV.findall(t)), len(LAT.findall(t))
    return "none" if d + l == 0 else "dev" if l == 0 else "lat" if d == 0 else "mixed"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "candidate_train_manifest.jsonl").exists(), "candidate manifest exists; refusing to overwrite"
    items, seen = [], set()
    for l in open(PD / "v4_full_w4.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["id"] not in seen:
            seen.add(d["id"]); items.append(d)
    scan = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "experiments/v5/label_scan/scan.jsonl", encoding="utf-8")}
    aud = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "experiments/v5/data_audit/rows.jsonl", encoding="utf-8")}
    prev = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "experiments/v5/label_scan/exclude_v5.jsonl", encoding="utf-8")}
    eg, et = set(), set()
    for n in EVAL_SETS:
        for l in open(PD / f"{n}.jsonl", encoding="utf-8"):
            d = json.loads(l); eg.add(d["group"]); et.add(d["text"])
    for l in open(ROOT / "experiments/v5/v5_dev_vaani.jsonl", encoding="utf-8"):
        d = json.loads(l); eg.add(d["group"]); et.add(d["text"])

    etn = {text_norm(t) for t in et}
    kept, trail, review = [], [], []
    for it in items:
        s, a = scan[it["id"]], aud[it["id"]]
        src, lang = it["source"], it["language"]
        reasons, decision, new_lang = [], "keep", lang
        ev = {"cer": s["cer"], "len_ratio": s["len_ratio"], "heard": s["hyp"], "extra_words": a["extra_words_in_transcript"],
              "missing_words": a["speech_missing_from_transcript"], "start_cut": a["start_cut"], "end_cut": a["end_cut"],
              "clip_frac": a["clip"], "snr": a["snr"]}
        aligned = (not a["extra_words_in_transcript"] and not a["speech_missing_from_transcript"]
                   and 0.5 <= s["len_ratio"] <= 1.6 and s["cer"] <= 0.6)
        if it["id"] in prev:                                          # earlier cleanup (kept, with its own reason)
            decision, reasons = "exclude", [f"v5_label_scan:{prev[it['id']]['reason']}"]
        elif src == "hien_mucs_v1" and lang == "en":                  # Task 2
            rs, hs = script(s["ref"]), script(s["hyp"])
            ev.update(ref_script=rs, heard_script=hs, source_label="hi-en (MUCS corpus is code-switched)")
            if len(s["ref"].replace(" ", "")) <= 2:
                decision, reasons = "exclude", ["mucs_en:transcript_is_a_single_letter"]
            elif rs == "lat" and hs == "lat":
                reasons = ["mucs_en:english_confirmed(transcript latin, model heard latin)"]
            elif rs == "mixed" and hs == "mixed":
                new_lang, reasons = "hi-en", ["mucs_en:relabel_hinglish(transcript has hindi words, model also heard hindi words; corpus label hi-en)"]
            else:
                decision, reasons = "exclude", [f"mucs_en:ambiguous(transcript {rs}, model heard {hs})"]
            if decision != "exclude" and not aligned:
                decision, reasons = "exclude", reasons + ["mucs:transcript_not_aligned"]
        elif src == "hien_mucs_v1":                                   # Task 3
            if a["extra_words_in_transcript"]:
                decision, reasons = "exclude", ["mucs_hien:transcript_has_words_absent_from_audio"]
                if a["end_cut"]:
                    review.append({"id": it["id"], "why": "end clipped + extra words: maybe only the last words are cut "
                                   "off; a trimmed transcript is possible but NOT applied (needs listening)", **ev, "ref": s["ref"]})
            elif not aligned:
                decision, reasons = "exclude", ["mucs_hien:unusable(transcript does not match audio)"]
            elif a["end_cut"]:
                reasons = ["mucs_hien:end_clipped_but_aligned(kept)"]
        elif src in ("hi_shrutilipi_v1", "en_nptel"):                 # Tasks 4 and 5
            tag = "shrutilipi" if src == "hi_shrutilipi_v1" else "nptel"
            if a["clip"] > 0.001:
                decision, reasons = "exclude", [f"{tag}:distorted(digital clipping > 0.1 % of samples, V5 audio rule)"]
            elif not aligned:
                decision, reasons = "exclude", [f"{tag}:misaligned_or_incomplete_transcript"]
            elif a["start_cut"] or a["end_cut"]:
                reasons = [f"{tag}:clipped_edge_but_aligned(kept)"]
            else:
                reasons = [f"{tag}:clean_aligned"]
        if decision == "keep" and (it["group"] in eg or it["text"] in et or text_norm(it["text"]) in etn):
            decision, reasons = "exclude", reasons + ["leak:shares_speaker_or_transcript_with_eval"]
        tn = text_norm(it["text"])
        row = {**it, "language_orig": lang, "language": new_lang, "text_orig": it["text"], "text_norm": tn,
               "decision": decision, "reasons": reasons}
        if decision == "keep":
            kept.append(row)
        if decision == "exclude" or new_lang != lang or tn != it["text"]:
            trail.append({"id": it["id"], "source": src, "group": it["group"], "sec": round(it["n"] / SR, 2),
                          "decision": decision, "language_orig": lang, "language": new_lang, "text_orig": it["text"],
                          "text_norm": tn, "reasons": reasons, "evidence": ev})

    def wj(name, rows):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    wj("candidate_train_manifest.jsonl", kept); wj("audit_trail.jsonl", trail); wj("review_candidates.jsonl", review)
    (OUT / "normalisation_policy.json").write_text(json.dumps({
        "name": "tn-v2-proposal", "base": "tn-v1 (src/text/normalize.py: NFC, lowercase Latin, punctuation -> space, keep apostrophe, collapse spaces)",
        "english_american_to_british": EN_MAP, "english_not_mapped": ["check/cheque", "tire", "meter", "program", "its/it's"],
        "hindi_anusvara_to_chandrabindu_whole_words": HI_CHANDRABINDU,
        "hindi_chandrabindu_with_upper_vowel_sign_to_anusvara": True,
        "hindi_nukta_removed_only_on_letters_that_cannot_take_it": sorted(set("अआइईउऊएऐओऔचछझञटठणतथदधनपबभमरलवशषसह")),
        "hinglish": "kept as written; Devanagari-written English words are NOT transliterated",
        "scoring": "apply the same tn-v2 to references and hypotheses; always also report strict (tn-v1) scores"},
        indent=1, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------ tables
    def hrs(rs):
        return round(sum(r["n"] for r in rs) / SR / 3600, 2)
    by_src = defaultdict(lambda: {"orig": [], "kept": []})
    for it in items:
        by_src[f"{it['source']}|{it['language']}"]["orig"].append(it)
    for r in kept:
        by_src[f"{r['source']}|{r['language_orig']}"]["kept"].append(r)
    src_table = {k: {"orig_h": hrs(v["orig"]), "orig_clips": len(v["orig"]),
                     "prev_cleanup_h": hrs([i for i in v["orig"] if i["id"] in prev]),
                     "orig_after_prev_cleanup_h": hrs([i for i in v["orig"] if i["id"] not in prev]),
                     "kept_h": hrs(v["kept"]), "kept_clips": len(v["kept"]),
                     "speakers_orig": len({i["group"] for i in v["orig"]}), "speakers_kept": len({i["group"] for i in v["kept"]})}
                 for k, v in sorted(by_src.items())}
    lang_table = {}
    for L in ("hi", "hi-en", "en"):
        o = [i for i in items if i["language"] == L]; kk = [r for r in kept if r["language"] == L]
        lang_table[L] = {"orig_h": hrs(o), "kept_h": hrs(kk), "speakers_kept": len({r["group"] for r in kk})}
    excl_reasons = Counter(); excl_hours = defaultdict(float)
    for t in trail:
        if t["decision"] == "exclude":
            k = t["reasons"][-1]
            k = re.sub(r"\(.*", "", k)
            excl_reasons[k] += 1; excl_hours[k] += t["sec"] / 3600
    keep_notes = Counter(re.sub(r"\(.*", "", r["reasons"][0]) for r in kept if r["reasons"])
    keep_notes_h = defaultdict(float)
    for r in kept:
        if r["reasons"]:
            keep_notes_h[re.sub(r"\(.*", "", r["reasons"][0])] += r["n"] / SR / 3600
    leak = {"kept_clips_sharing_eval_speaker": sum(r["group"] in eg for r in kept),
            "kept_clips_sharing_eval_transcript": sum(r["text"] in et for r in kept),
            "kept_clips_sharing_eval_transcript_after_norm": sum(r["text_norm"] in etn for r in kept)}
    w_orig = Counter(w for i in items for w in i["text"].split())
    S = {"input": {"list": "v4_full_w4", "unique_clips": len(items), "hours": hrs(items)},
         "kept": {"clips": len(kept), "hours": hrs(kept), "speakers": len({r["group"] for r in kept})},
         "excluded_total_h": round(hrs(items) - hrs(kept), 2),
         "relabelled": {"clips": sum(r["language"] != r["language_orig"] for r in kept),
                        "hours": hrs([r for r in kept if r["language"] != r["language_orig"]])},
         "text_norm_changed": {"clips": sum(r["text_norm"] != r["text_orig"] for r in kept),
                               "words_changed": sum(sum(a != b for a, b in zip(r["text_orig"].split(), r["text_norm"].split())) for r in kept)},
         "exclusion_reasons": {k: {"clips": v, "hours": round(excl_hours[k], 2)} for k, v in excl_reasons.most_common()},
         "kept_with_notes": {k: {"clips": v, "hours": round(keep_notes_h[k], 2)} for k, v in keep_notes.most_common()},
         "review_candidates": len(review), "by_source": src_table, "by_language": lang_table, "leakage": leak,
         "manifest_sha256": hashlib.sha256((OUT / "candidate_train_manifest.jsonl").read_bytes()).hexdigest()}
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in S.items() if k != "by_source"}, indent=1, ensure_ascii=False))
    for k, v in src_table.items():
        print(k, v)


if __name__ == "__main__":
    main()
