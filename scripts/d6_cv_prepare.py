"""D6 manifest PROPOSAL with Common Voice (CV) 27.0 English India-accent v2 as the second English source.
Owner 2026-12-09: v2 approved as the English source; manifest PROPOSAL + data-validation report only.
NOT done here: no packed set / .pcm is written, no config run, no training. Svarah is never read.

Design (same controlled variable as the draft D6: docs/D6_DESIGN_DRAFT.md):
  base = D4/E2 training set v1_e2_train_clean (9.5 h);
  NPTEL: per course, seeded, keep ~50 % of each course's hours (identical seed/procedure as scripts/d6_prepare.py)
         -> removed hours H (1.831 h);
  CV:    whole speakers go to TRAIN until CV train hours reach H; selection is gender-stratified (each gender gets
         its share of H in proportion to its share of v2 hours) and seeded; the 20 owner-reviewed clips' speakers are
         forced into TRAIN. All remaining CV speakers form a speaker-disjoint CV DEV set (monitoring only; never
         used for training, checkpoint selection or early stopping).
Transcripts: tn-v1 normalize_for_asr(CV sentence); owner CORRECT decisions replace the sentence (only #4 differs
  in words). Raw sentence kept in raw_text; corrected items keep text_before_review.
Outputs (data/d6_cv/, new dir, refuses to overwrite):
  d6_cv_train_manifest_PROPOSAL.jsonl  base-kept items (pcm_set v1_e2_train_clean) + CV train items
                                       (pcm_set "v1_cv27_india_v2" = PROPOSED packed audio set; offsets assigned
                                        only when the owner approves packing)
  cv_dev_PROPOSAL.jsonl                CV dev items (speaker-disjoint)
  cv_train_audit.tsv                   one row per CV train clip (signal + transcript checks)
  removed_nptel.jsonl                  NPTEL items dropped from the base
  summary.json                         composition, exclusions, checks
"""
import csv
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import normalize_for_asr  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SEED, SR = 20261209, 16000
CV_DIR = Path("D:/STT-60db-data/raw/en_cv27_india_v2")
OUT = ROOT / "data/d6_cv"
PCM_SET = "v1_cv27_india_v2"
VAL_TEST_SETS = ("v1_val", "v1_val_clean", "v1_test_pilot", "pilot_v2_val", "v1_e1_heldout60", "v1_e1_heldout60b")


APOS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})  # curly/modifier apostrophes -> ASCII '
MOJIBAKE = re.compile("[ÂÃâ][-¿]?")      # UTF-8 decoded as Latin-1/CP1252 (e.g. 'Thatâs')


def cv_text(raw):
    """CV transcript pre-step before tn-v1: curly apostrophes -> ASCII (else tn-v1 splits "haven’t" -> "haven t")."""
    return normalize_for_asr(raw.translate(APOS))


def main():
    assert not OUT.exists(), f"{OUT} exists; refusing to overwrite"
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    rng = random.Random(SEED)
    # ---- NPTEL halving: identical to scripts/d6_prepare.py (same seed, same rng call order)
    base = [json.loads(l) for l in open(packed / "v1_e2_train_clean.jsonl", encoding="utf-8")]
    for it in base:
        it["pcm_set"] = "v1_e2_train_clean"
    by_course = defaultdict(list)
    for it in base:
        if it["source"] == "en_nptel":
            by_course[it["group"]].append(it)
    keep_ids, removed = set(), []
    for c in sorted(by_course):
        its = sorted(by_course[c], key=lambda x: x["id"]); rng.shuffle(its)
        tot, acc = sum(x["n"] for x in its) / SR, 0.0
        for x in its:
            if acc < tot / 2:
                keep_ids.add(x["id"]); acc += x["n"] / SR
            else:
                removed.append(x)
    H = sum(x["n"] for x in removed) / SR
    kept_base = [it for it in base if it["source"] != "en_nptel" or it["id"] in keep_ids]
    # ---- CV v2 rows + quality + owner review
    rows = list(csv.DictReader(open(CV_DIR / "selected.tsv", encoding="utf-8"), delimiter="\t",
                               quoting=csv.QUOTE_NONE, escapechar="\\"))
    q = {json.loads(l)["path"]: json.loads(l) for l in open(ROOT / "data/cv27_india_v2_quality.jsonl", encoding="utf-8")}
    rev = list(csv.DictReader(open(ROOT / "exports/cv27_india_samples/review.tsv", encoding="utf-8"), delimiter="\t"))
    dec = {r["clip_id"]: (r["decision (ACCEPT/REJECT/CORRECT)"].strip().upper(), r["corrected_transcript"].strip())
           for r in rev}
    assert len(dec) == 20 and all(d in ("ACCEPT", "CORRECT") for d, _ in dec.values()), "review incomplete / REJECT"
    items, excluded = [], []
    for r in rows:
        d, corr = dec.get(r["path"], ("", ""))
        if MOJIBAKE.search(r["sentence"]):
            excluded.append({"clip": r["path"], "reason": "mojibake in transcript", "raw_text": r["sentence"]}); continue
        text = cv_text(r["sentence"])
        it = {"id": f"en_cv27:{r['path']}", "language": "en", "source": "en_cv27_india", "group": f"cv-speaker:{r['client_id']}",
              "raw_text": r["sentence"], "text": text, "n": round(q[r["path"]]["dur"] * SR), "pcm_set": PCM_SET,
              "offset": None, "audio_src": f"{CV_DIR.as_posix()}/clips/{r['path']}", "gender": r["gender"] or "unknown",
              "age": r["age"] or "unknown", "review": d or "unreviewed"}
        if d == "CORRECT":
            new = cv_text(corr)
            if new != text:
                it["text_before_review"] = text; it["text"] = new
        items.append(it)
    # ---- speaker-level, gender-stratified train/dev split
    spk = defaultdict(list)
    for it in items:
        spk[it["group"]].append(it)
    forced = {it["group"] for it in items if it["review"] != "unreviewed"}
    g_of = {s: Counter(i["gender"] for i in v).most_common(1)[0][0] for s, v in spk.items()}
    hrs = lambda s: sum(i["n"] for i in spk[s]) / SR
    tot_by_g = defaultdict(float)
    for s in spk:
        tot_by_g[g_of[s]] += hrs(s)
    total = sum(tot_by_g.values())
    train_spk = set(forced)
    got_by_g = defaultdict(float)
    for s in forced:
        got_by_g[g_of[s]] += hrs(s)
    for g in sorted(tot_by_g):
        quota = H * tot_by_g[g] / total
        pool = sorted(s for s in spk if g_of[s] == g and s not in forced); rng.shuffle(pool)
        for s in pool:
            if got_by_g[g] + hrs(s) / 2 > quota:   # add a speaker only if it brings us closer to the quota
                continue
            train_spk.add(s); got_by_g[g] += hrs(s)
    cv_train = [i for i in items if i["group"] in train_spk]
    cv_dev = [i for i in items if i["group"] not in train_spk]
    manifest = kept_base + cv_train
    # ---- transcript + isolation checks
    def chars(t): return Counter(c for c in t if not (c.isascii() and (c.isalpha() or c in " '")))
    raw_non_ascii = Counter(c for i in items for c in i["raw_text"] if not c.isascii())
    norm_odd = sum((chars(i["text"]) for i in items), Counter())
    vt_text, vt_groups = set(), set()
    for name in VAL_TEST_SETS:
        p = packed / f"{name}.jsonl"
        if p.exists():
            for l in open(p, encoding="utf-8"):
                j = json.loads(l); vt_text.add(j["text"]); vt_groups.add(j["group"])
    base_text = {it["text"] for it in kept_base}
    sent_cnt = Counter(i["text"] for i in items)
    tr_sent, dev_sent = {i["text"] for i in cv_train}, {i["text"] for i in cv_dev}
    audit = []
    for i in cv_train:
        qq = q[i["id"].split(":", 1)[1]]
        ids = tok.encode(i["text"])
        audit.append({"clip": i["id"].split(":", 1)[1], "speaker": i["group"][11:23], "gender": i["gender"],
                      "review": i["review"], "dur_s": round(i["n"] / SR, 2), "snr_db": round(qq["snr_db"], 1),
                      "cps": round(qq["cps"], 1), "frames_per_label": round(qq["fpl"], 2),
                      "starts_mid_speech": qq["starts_mid_speech"], "ends_mid_speech": qq["ends_mid_speech"],
                      "unk": ids.count(1), "sentence_repeats_in_v2": sent_cnt[i["text"]],
                      "also_in_cv_dev": int(i["text"] in dev_sent), "in_val_test_text": int(i["text"] in vt_text),
                      "raw_text": i["raw_text"], "text": i["text"]})
    OUT.mkdir(parents=True)
    with open(OUT / "cv_train_audit.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]), delimiter="\t"); w.writeheader(); w.writerows(audit)
    for fn, data in (("d6_cv_train_manifest_PROPOSAL.jsonl", manifest), ("cv_dev_PROPOSAL.jsonl", cv_dev),
                     ("removed_nptel.jsonl", removed)):
        with open(OUT / fn, "w", encoding="utf-8") as f:
            for it in data:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    H_ = lambda L: round(sum(i["n"] for i in L) / SR / 3600, 3)
    by = lambda L, k: {a: H_([i for i in L if i[k] == a]) for a in sorted({i[k] for i in L})}
    spk_g = lambda L: dict(Counter(g_of[s] for s in {i["group"] for i in L}))
    summ = {
        "status": "PROPOSAL - not packed, not approved, no training",
        "base_set": "v1_e2_train_clean (D4/E2 training set)",
        "hours_base_by_language": by(base, "language"),
        "hours_d6_by_language": by(manifest, "language"), "hours_d6_by_source": by(manifest, "source"),
        "clips_d6_by_source": dict(Counter(i["source"] for i in manifest)), "d6_total_hours": H_(manifest),
        "nptel": {"hours_removed": round(H / 3600, 3), "clips_removed": len(removed), "courses_before": len(by_course),
                  "courses_after": len({i["group"] for i in kept_base if i["source"] == "en_nptel"})},
        "cv_v2": {"clips": len(items), "hours": H_(items), "speakers": len(spk)},
        "cv_train": {"clips": len(cv_train), "hours": H_(cv_train), "speakers": len({i["group"] for i in cv_train}),
                     "speakers_by_gender": spk_g(cv_train), "hours_by_gender": by(cv_train, "gender"),
                     "reviewed_clips": sum(i["review"] != "unreviewed" for i in cv_train),
                     "text_changed_by_review": sum("text_before_review" in i for i in cv_train)},
        "cv_dev_monitoring_only": {"clips": len(cv_dev), "hours": H_(cv_dev), "speakers": len({i["group"] for i in cv_dev}),
                                   "speakers_by_gender": spk_g(cv_dev), "hours_by_gender": by(cv_dev, "gender")},
        "exclusions": {"cv_not_in_v2_selection": "see D:/.../en_cv27_india_v2/stats.json rejection_reasons",
                       "cv_v2_clips_dropped": len(excluded), "cv_v2_dropped_detail": excluded, "nptel_clips_removed": len(removed)},
        "transcripts": {"cv_pre_step": "curly apostrophes -> ASCII apostrophe before tn-v1",
                        "clips_with_curly_apostrophe": sum(1 for i in items if "’" in i["raw_text"] or "‘" in i["raw_text"]),
                        "normalisation": "tn-v1 normalize_for_asr (NFC, lowercase, punctuation/symbols -> space, "
                                         "apostrophe kept, whitespace collapsed)",
                        "raw_non_ascii_chars": {unicodedata.name(c): n for c, n in raw_non_ascii.most_common()},
                        "normalised_chars_outside_a-z_space_apostrophe": {unicodedata.name(c): n for c, n in norm_odd.most_common()},
                        "cv_train_clips_with_unk": sum(a["unk"] > 0 for a in audit),
                        "cv_train_clips_with_digits": sum(any(c.isdigit() for c in i["text"]) for i in cv_train),
                        "cv_sentences_read_by_2plus_speakers_v2": sum(1 for s, c in sent_cnt.items() if c > 1)},
        "separation_checks": {
            "speaker_overlap_cv_train_dev": len({i["group"] for i in cv_train} & {i["group"] for i in cv_dev}),
            "cv_train_sentences_also_in_cv_dev": len(tr_sent & dev_sent),
            "cv_sentences_in_val_test_sets_text": len({i["text"] for i in items} & vt_text),
            "cv_sentences_in_base_train_text": len({i["text"] for i in items} & base_text),
            "cv_groups_in_val_test_sets": len({i["group"] for i in items} & vt_groups),
            "svarah_items_in_manifest": sum(i["source"] == "en_svarah" for i in manifest),
            "peoples_speech_items_in_manifest": sum("peoples" in i["source"] for i in manifest),
            "duplicate_ids": len(manifest) - len({i["id"] for i in manifest}),
            "cv_clip_duration_range_s": [round(min(i["n"] for i in items) / SR, 2), round(max(i["n"] for i in items) / SR, 2)],
            "val_test_sets_checked": [n for n in VAL_TEST_SETS if (packed / f"{n}.jsonl").exists()],
            "svarah_note": "Svarah not read (owner rule); different corpus/speakers by construction"},
    }
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
