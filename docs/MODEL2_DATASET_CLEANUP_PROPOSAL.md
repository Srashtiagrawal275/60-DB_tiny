# Model 2 dataset cleanup: proposal (2026-12-19)

**Status:** this is a proposal. Nothing has been trained and nothing existing has been changed. It needs owner approval before any training change.

**Scope:** the Model 2 / V4 training list `v4_full_w4`, with 195,006 unique clips (337.74 h). The model architecture is unchanged.

**How it was built:** `scripts/m2_cleanup_proposal.py` (read-only). Its inputs are:
- the label scan (`experiments/v5/label_scan/`, CTC hypothesis of `final_u036200` for every clip);
- the data audit (`experiments/v5/data_audit/`, audio and transcript measures for every clip).

**Outputs** (new directory `experiments/v5/model2_cleanup/`):

| File | Content |
|---|---|
| `candidate_train_manifest.jsonl` | 181,525 kept clips; sha256 `1dd31a0b…`, the full value is in `summary.json` |
| `audit_trail.jsonl` | every excluded, relabelled or text-normalised clip, with its evidence |
| `review_candidates.jsonl` | 598 clips where a correction might be possible but was **not** applied |
| `normalisation_policy.json` | the exact text rules |
| `summary.json` | all numbers in this document |

**The original manifest is unchanged.** `v4_full_w4.jsonl` sha256 is `214d46fc…ba3`, identical before and after, and it matches its meta file.

---

## 1. Reconciliation: the "missing 48 hours"

- **The full list is 337.74 h before cleanup, and 323.6 h after the earlier 14.1 h label-scan cleanup.**
- **Where 290 h comes from:** the per-source table in the audit report is *after* cleanup. Summing it without the **IndicVoices row (33.6 h)** gives exactly 290.0 h.
- **The arithmetic:** 290.0 + 33.6 (IndicVoices) + 14.1 (cleanup) = 337.7 h. Nothing is missing.
- **Two other numbers you may see:**
  - 463.9 h in `v4_full_w4.meta.json` counts **repeats**: Vaani ×4 and NISP-hi ×2 in that list. It is not unique audio.
  - The 707 h / 732 h figures used for V5 add the new Vaani and English data. They are not part of this proposal.

**Exact source-wise accounting (unique audio, hours):**

| Source / label | Original | Earlier cleanup | After earlier cleanup | **Proposed kept** | Speakers orig → kept |
|---|---|---|---|---|---|
| en_cv21_india / en | 58.00 | 0.00 | 58.00 | **58.00** | 2015 → 2014 |
| en_cv27_india / en | 1.42 | 0.00 | 1.42 | **1.42** | 149 → 149 |
| en_nisp / en | 25.86 | 0.00 | 25.86 | **25.86** | 261 → 261 |
| en_nptel / en | 28.10 | 0.01 | 28.09 | **25.89** | 47 → 47 |
| hi_cv27 / hi | 2.97 | 0.00 | 2.97 | **2.97** | 171 → 171 |
| hi_indicvoices / hi | 33.57 | 0.02 | 33.56 | **33.56** | 1559 → 1559 |
| hi_kathbath / hi | 39.03 | 0.00 | 39.03 | **39.03** | 73 → 73 |
| hi_shrutilipi_v1 / hi | 34.34 | 0.00 | 34.34 | **31.55** | 5 → 5 |
| hien_mucs_v1 / en | 2.67 | 0.32 | 2.35 | **1.85** (1.63 relabelled hi-en) | 336 → 286 |
| hien_mucs_v1 / hi | 9.16 | 9.16 | 0.00 | **0.00** | 486 → 0 |
| hien_mucs_v1 / hi-en | 58.90 | 4.59 | 54.30 | **51.10** | 500 → 496 |
| nisp_hi / hi | 2.51 | 0.07 | 2.43 | **2.43** | 53 → 53 |
| vaani_en / en | 11.47 | 0.00 | 11.47 | **11.46** | 756 → 756 |
| vaani_hi-en / hi-en | 15.22 | 0.00 | 15.22 | **15.21** | 3859 → 3857 |
| vaani_hi / hi | 14.52 | 0.00 | 14.52 | **14.52** | 5222 → 5220 |
| **Total** | **337.74** | **14.17** | **323.57** | **314.84** | **13,660 kept** |

Note on MUCS: the earlier cleanup also counts 4.59 h of MUCS hi-en and 0.32 h of MUCS en.

**By language** (label after the proposed correction):

| Language | Original | Proposed kept | Speakers kept |
|---|---|---|---|
| Hindi (hi) | 136.10 | 124.05 | 7,080 |
| Hinglish (hi-en) | 74.12 | 67.94 (includes +1.63 h relabelled from MUCS "en") | 4,353 |
| English (en) | 127.52 | 122.85 | 3,299 |
| **Total** | **337.74** | **314.84** | |

**In total, 22.90 h (6.8 %) are excluded:** the earlier 14.17 h plus 8.73 h from this proposal. Everything else is kept.

---

## 2. MUCS "English" (2.67 h, 1,546 clips)

**Finding:** MUCS is a code-switched Hindi–English corpus, and **every MUCS clip's source label is `hi-en`**. The "en" label came from a V4 rule that counted scripts: 70 % or more Latin words made a clip "en". This is exactly the kind of script-only labelling the owner's rule 6 forbids.

**Evidence used per clip:**
- the transcript script;
- the script of what the model actually heard (CTC hypothesis of `final_u036200`);
- the alignment measures.

No clip was relabelled on its transcript script alone.

| Transcript | Model heard | Clips | Proposed | Why |
|---|---|---|---|---|
| Latin only | Latin only | 264 | **keep as English** (202 kept; others fail alignment or the earlier cleanup) | transcript and audio agree |
| Latin + Hindi words | Latin + Hindi words | 1,030 | **relabel to Hinglish** (870 kept, 1.63 h) | the Hindi words ("पर जाएँ", "और", "करें") are in the transcript **and** heard in the audio; matches the corpus label |
| Disagree (Latin vs mixed, Latin vs Hindi, mixed vs Latin) | — | 248 | **exclude as ambiguous** (160 after earlier cleanup) | evidence conflicts, so no relabel |
| Single letter ("a", "b") | — | 4 | **exclude** (3 not already excluded) | no usable speech/text pair |

No clip was classed as Hindi: every one has at least 70 % English words.

---

## 3. MUCS Hinglish (54.30 h after earlier cleanup)

| Category | Clips | Hours | Proposed |
|---|---|---|---|
| Transcript contains words absent from the audio (3 or more words and 30 % or more of the transcript not heard) | 1,255 | 2.75 | **exclude** |
| Transcript does not match audio (length ratio outside 0.5–1.6, or CER over 60 %) | 203 | 0.45 | **exclude as unusable** |
| End clipped but transcript aligned | 14,702 | 26.90 | **keep** |
| Clean | rest | rest | keep |

**No transcript was corrected.** 598 clips (MUCS) are end-clipped **and** have extra words. For those, removing the last word(s) of the transcript *might* fix them, but the evidence comes from a model and is not reliable. They are listed in `review_candidates.jsonl` and excluded until someone listens to them.

---

## 4. Shrutilipi (34.34 h; Hindi news, only 5 speaker groups)

| Category | Clips | Hours | Proposed |
|---|---|---|---|
| Clean and aligned | 1,711 | 3.22 | keep |
| Clipped edge but aligned | 15,181 | 28.33 | **keep** |
| Distorted (digital clipping on more than 0.1 % of samples; the same rule as all new V5 audio) | 1,405 | 2.67 | exclude |
| Misaligned or incomplete transcript | 101 | 0.12 | exclude |

**92 % of the source is kept.** It was not discarded wholesale.

---

## 5. NPTEL (28.10 h; lectures, 47 courses)

| Category | Clips | Hours | Proposed |
|---|---|---|---|
| Clean and aligned | 6,658 | 14.28 | keep |
| Clipped start/end but aligned | 5,486 | 11.62 | **keep** |
| Misaligned or extra words in transcript | 1,092 | 1.15 | exclude |
| Distorted | 423 | 1.04 | exclude |

**92 % of the source is kept, and all 47 courses remain.**

---

## 6. Text normalisation policy (`tn-v2-proposal`)

Both versions are kept for every clip: `text_orig` (the current training text, tn-v1) and `text_norm`. **7,505 kept clips (8,993 words) change.** The current text is never lost.

| Area | Rule | Main changes |
|---|---|---|
| Base | unchanged tn-v1: Unicode NFC, lowercase Latin, punctuation → space, keep the apostrophe, collapse spaces | — |
| English spelling | American → British, the Indian standard. **Only** for a fixed word list (colour, centre, grey, behaviour, organise, realise, …). Ambiguous words are **not** mapped: check/cheque, tire, meter, program, its/it's | color→colour 1,894; center→centre 252; organization→organisation 102 |
| Hindi spelling | anusvara → chandrabindu **only for 24 listed whole words** where chandrabindu is the standard spelling and the test references mostly use it (यहाँ 563 vs यहां 242; हाँ 200 vs 3). **No global ं↔ँ mapping**, because that would merge different words such as हंस (swan) and हँस (laugh) | यहां→यहाँ 2,917; पांच→पाँच 581; जहां→जहाँ 580 |
| Hindi Unicode | chandrabindu written with an upper vowel sign → anusvara (मेँ → में; the standard form). Nukta removed **only** where it cannot occur (e.g. प़र → पर). Valid nuktas (क़ ख़ ग़ ज़ ड़ ढ़ फ़) are kept | rare typos |
| Hinglish | kept as written. **Devanagari-written English words are not transliterated** | — |
| Apostrophes | already consistent ("don't" 465 vs "dont" 15); unchanged | — |

**Scoring must change with training.** The test references are themselves inconsistent (colour 265 / color 106; यहाँ 563 / यहां 242). If training uses `tn-v2`, results must be scored after applying `tn-v2` to **both** references and hypotheses. The strict tn-v1 score should always be reported alongside, so nothing is hidden.

---

## 7. Exclusions: complete list (22.90 h)

| Reason | Clips | Hours |
|---|---|---|
| Earlier cleanup: MUCS "hi" class (Hinglish lectures with English written in Devanagari, labelled hi) | 5,887 | 9.16 |
| Earlier cleanup: MUCS segment text does not match audio | 2,719 | 4.91 |
| MUCS Hinglish: transcript has words absent from the audio | 1,255 | 2.75 |
| Shrutilipi: distorted | 1,405 | 2.67 |
| NPTEL: misaligned or extra words | 1,092 | 1.15 |
| NPTEL: distorted | 423 | 1.04 |
| MUCS Hinglish: unusable | 203 | 0.45 |
| MUCS English → Hinglish/English but transcript not aligned | 105 | 0.28 |
| MUCS English: ambiguous evidence | 160 | 0.22 |
| Shrutilipi: misaligned or incomplete | 101 | 0.12 |
| Earlier cleanup: NISP-hi wrong audio | 37 | 0.07 |
| Earlier cleanup: length mismatch (other sources) | 67 | 0.04 |
| Shares a speaker or transcript with an eval/dev set (mostly speakers of the new V5 Vaani dev set) | 24 | 0.02 |
| MUCS English: single letter | 3 | 0.00 |

---

## 8. Train/validation/test separation (checked)

The 13 eval/test sets of V4, plus the new V5 Vaani dev set, were checked against the kept clips:

| Check | Kept clips matching |
|---|---|
| Same speaker as an eval/dev set | **0** |
| Same transcript as an eval/dev set | **0** |
| Same transcript **after** tn-v2 normalisation | **0** (3 such clips found and excluded) |

---

## 9. Remaining quality risks

1. **No human listening yet.** "Words absent from audio", "aligned" and the MUCS language evidence come from the current model's hypothesis plus audio measures. They are strong signals, not ground truth. A listening sample of about 20 clips per category (about 200 clips) would confirm the error rates of these rules.
2. **The clipped-edge detector is coarse.** It also flags about 20 % of clean Vaani clips. The 55 h kept as "clipped but aligned" are kept *because* their transcripts align; the clipping itself is unverified.
3. **Shrutilipi has only 5 speaker groups** (news channels). Its 31.6 h adds little voice variety.
4. **MUCS hi-en is lecture-domain** (Spoken Tutorial), and much of it is end-clipped.
5. **The new V5 data** (383.7 h Vaani, CV 28.0, NPTEL) is **not** covered by this proposal. The new Vaani has not yet had the transcript audit, because its audio is on Hugging Face only.
6. **The normalisation changes the output convention.** It must be applied to scoring at the same time (section 6).
7. **598 review candidates** are excluded but may be recoverable by a listener.

---

## 10. What approval would mean

If approved:
1. Use `candidate_train_manifest.jsonl` as the cleaned Model 2 part of V5, with `text_norm` as the training target.
2. Add the tn-v2 scoring (strict tn-v1 also reported).

**Nothing else changes, and no training starts without a separate approval.**
