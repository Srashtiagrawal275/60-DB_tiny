# Vaani audit and proposed balanced set (2026-12-14) — NOT packed, NOT trained

Owner instruction 2026-12-14: audit Vaani Hindi / Indian English / Hinglish, target 10 h + 10 h + 10 h only if the data
supports it, keep all metadata, export 60 listening samples, no training, no model/recipe change, no gate run before
approval. D8a, V2 and all existing training data untouched (all outputs are in new locations).

Source: HF `ARTPARK-IISc/Vaani-transcription-part` (CC BY 4.0, gated, terms accepted by owner), folders `audio/Hindi`
(281 parquet files) and `audio/English` (6). Script: `scripts/vaani_audit.py` (steps audit → select → fetch → final,
seed 20261214, refuses to overwrite).

| Output | Path |
|---|---|
| All 680,298 rows: metadata, original + cleaned transcript, class, text-rule result | `experiments/vaani/metadata_all.jsonl.gz` |
| Audit summary / district table | `experiments/vaani/audit_summary.json`, `district_usable_hours.tsv` |
| Candidate pool + audio QC per clip | `experiments/vaani/candidates.jsonl`, `candidates_qc.jsonl` |
| **Proposed training manifest** (21,069 clips, 30.00 h) | `experiments/vaani/proposed_train_manifest.jsonl` (sha256 `87d17c9f…c4de`) |
| Final report / transcript quality | `experiments/vaani/final_report.json`, `transcript_quality.json` |
| Original WAV bytes of 30,162 candidate clips (5.06 GB) | `C:/STT-60db-data-c/raw/vaani_v1/{hi,hi-en,en}/` |
| **60 listening samples** | `exports/vaani_samples/review.html` (+ `review.tsv` with decision column) |

## 1. Metadata and definitions
- File name = `IISc_VaaniProject_{vendor}_{State}_{District}_{SpeakerID}_{RecordingID}_{Image}_{start_ms}_{end_ms}.wav`;
  0 parse failures; state/district match the metadata columns. Speaker key = vendor/state/district/SpeakerID.
  Duration = end − start (exact; totals equal the dataset card: 1,003.78 h + 22.46 h).
- English words inside Hindi speech are written `कलर {color}`; the training text uses the Latin form, the original
  transcript is kept unchanged in every record. Tags (`<noise>`, `<pause>`, `[breathing]` …) are removed from the
  training text. Text normalisation = the pipeline's tn-v1 (`normalize_for_asr`).
- Classes: **Hindi** = no English word; **Hinglish** = ≥ 2 English words and < 80 % English (genuine code-switching);
  "light Hinglish" (exactly 1 English word, 228.6 h) is NOT used; **English** = English folder, no Devanagari.

## 2. Available vs usable hours (text rules, all splits)
| | Hindi | Hinglish | English |
|---|---|---|---|
| Available (raw) | 267.4 h | 507.2 h | 22.35 h |
| Usable | 199.0 h | 347.3 h | 18.2 h |
| Usable, Vaani **train** split | 128.0 h | 222.6 h | **11.85 h** |
| Usable, validation + test (not used) | 71.1 h | 124.7 h | 6.3 h |
| Speakers / districts (usable) | 43,120 / 146 | 50,832 / 149 | 1,186 / 71 |
| Clip length p5 / p50 / p95 (usable) | 2.0 / 3.9 / 9.1 s | 2.6 / 5.8 / 11.6 s | 1.7 / 3.7 / 7.8 s |

No speaker appears in more than one Vaani split (0 overlap, every language).
Hinglish depth (raw): 1 English word 228.6 h, 2–3 294.0 h, 4–6 159.8 h, 7+ 53.4 h.

## 3. Rejections
**Text rules** (hours): incomplete recording (transcript ends with `--`) hi 56.0 / hinglish 120.4 / en 2.5;
unintelligible or other-language segment 11.7 / 26.1 / 1.2; English brace with no Devanagari word before it
0.03 / 13.0 / 0.4; digits, bad characters, speaking rate, 1–20 s duration ≈ 0.7 / 0.3 / 0.01.
→ about 22 % of Hindi + Hinglish hours are incomplete recordings.

**Audio rules** on the downloaded candidates (16.0 / 16.1 / 11.85 h): all 30,162 clips are 16 kHz mono PCM-16;
0 duplicate audio; 0 header-vs-filename duration mismatches; SNR < 15 dB 0.76 / 0.61 / 0.17 h; speaking rate on active
speech outside 6–25 chars/s 0.69 / 0.18 / 0.09 h; clipping 0 / 0 / 0.02 h; unknown token / CTC-infeasible ≈ 0.05 h.
Passed: **14.53 / 15.22 / 11.56 h**.

## 4. Human vs synthetic
All Vaani audio is crowd-sourced phone recordings of real speakers describing images (project description); no TTS
source is part of this dataset. Checks: every clip has vendor + speaker + recording IDs and segment times; 0 duplicate
audio files among 30,162 clips; only 131 of 20,820 training texts are shared by > 1 speaker (short generic sentences).
**Synthetic: 0 found.** No automatic synthetic-speech detector was run; the listening review is the final check.

## 5. Transcript quality (proposed set)
| | Hindi | Hinglish | English |
|---|---|---|---|
| Words per clip | 14.6 | 21.6 | 10.8 |
| Hindi words not in our V2 vocabulary | 3.1 % | 2.4 % | – |
| English words not in our V2 vocabulary | – | 4.4 % | 1.9 % |
| Clips with background-speech tag (kept) | 117 | 103 | 59 |

Out-of-vocabulary words are mostly real: Indian-English words (scooty, showroom, selfie, greenery, dhaba) and Hindi
spelling/dialect variants (कुर्सियां, बोहत, दिवार); a few are typos (e.g. `यहाँँ`, repeated vowel sign in 8 clips).
Transcript-to-audio accuracy cannot be measured automatically (no offline ASR); proxies passed (speaking rate,
CTC feasibility). **The 60-clip listening review is the transcript-accuracy check.**

## 6. Proposed balanced training manifest (Vaani train split only)
| | Hindi | Hinglish | English |
|---|---|---|---|
| Hours / clips | **10.00 h / 7,117** | **10.00 h / 5,218** | **10.00 h / 8,734** |
| Speakers | 4,077 | 3,000 | 744 |
| Districts / states | 134 / 28 | 140 / 28 | 65 / 28 |
| Female / male hours | 5.75 / 4.24 | 5.77 / 4.23 | **7.19 / 2.80** |
| SNR median | 26.0 dB | 26.4 dB | 28.2 dB |
| English words per clip (median) | 0 | 3 | 10 |
| Max per speaker / max district share | 2.6 min / 1.6 % | 1.9 min / 2.0 % | 4.8 min / **21.9 %** |

Caps: per speaker 3 min (hi, hinglish) / 10 min (en); per district 6 % (hi, hinglish); English has no district cap
because the English pool is too small (11.56 h passed, 10 h needed).

## 7. Risks the owner should know (possible new shortcuts)
1. **English comes from different regions.** English top states: Assam 2.5 h, Nagaland 2.1 h, Arunachal 1.5 h
   (KamrupMetropolitan alone 21.9 %). Hindi/Hinglish top states: Bihar, UP, Chhattisgarh, Maharashtra, AP.
   52 districts have all three languages. The model could learn "North-East accent → English".
2. **No speaker overlap between Hindi and English** (0 speakers; 578 speakers are in both Hindi and Hinglish).
3. **Vendor imbalance:** 90 % of English clips are from collection vendor K; Hindi is spread over M/K/S. Vendors may use
   different apps/phones → possible recording cue.
4. **English gender skew:** 72 % female (Hindi/Hinglish 58 %).
5. **10 h English uses 87 % of all usable Vaani-train English** — no room to grow English from Vaani.
Mitigation options (not applied, need decision): restrict all three languages to the 52 shared districts (smaller
set), or keep this set and add the other shared sources (NISP same-speaker hi+en, CV hi+en, MUCS hi/hinglish/en).

## 8. Not done (needs approval)
Packing into the training format, a Vaani evaluation set (from Vaani test split, speaker-disjoint), any gate config,
any training.

## 9. Added 2026-12-14 (owner: "yes start"): NISP same-speaker Hindi + English, and evaluation sets
**NISP Hindi transcript alignment** (`scripts/nisp_hi_align_check.py` → `experiments/nisp_hi_align/`). Hindi transcripts
have no clip ids. Prompt XMLs give the order: common sentence(s) (text only as JPG, `common_sents/` empty) → unique
sentences (blocks of `uniq/<spk>.txt`) → paragraph lines. Check = correlation of speech-only duration with transcript
length (NISP English, known mapping: 0.96, every speaker ≥ 0.97). Naive order 0.45 → wrong. Best offset per speaker
(84 speakers: unique sentences start at clip 1; 1 speaker at clip 2): 85/103 speakers ≥ 0.90 (17 below, 1 no file);
paragraph clips do NOT fit (1 speaker); 30 outlier clips dropped. **Usable 4.25 h of 9.33 h** (pooled corr 0.93).
Limitation: two swapped sentences of similar length would not be detected → 10 listening samples in
`exports/nisp_hi_samples/` (MATCH / WRONG_SENTENCE / PARTIAL).

**NISP pair proposal** (`scripts/nisp_pair_build.py`): Hindi clips + same speakers' English from `v2_en_nisp`, matched
hours per speaker; 38 Hindi clips failed the standard per-clip QC. Train (NISP train speakers, 5 V2-monitor speakers
excluded): hi 2.51 h + en 2.56 h, 53 speakers in both. Eval (NISP test speakers): hi 1.53 h + en 1.54 h, 32 speakers.

**Vaani evaluation set** (`scripts/vaani_eval_build.py` → `experiments/vaani/eval/proposed_eval_manifest.jsonl`, audio
`C:/STT-60db-data-c/raw/vaani_v1_eval/`): Vaani TEST split only, 0 speakers shared with Vaani train, same text + audio
rules, ≤ 60 s per speaker. Hindi 1.00 h / 774 clips / 507 speakers / 56 districts; Hinglish 1.00 h / 593 / 396 / 50;
English **0.44 h** / 377 / 153 / 30 (English test pool after rules is small and concentrated in few row groups;
North-East again: Assam, Nagaland, Arunachal). Hindi/Hinglish test speakers mostly Bihar, UP, Jharkhand, Chhattisgarh.

## 10. Added 2026-12-14 (owner: "yes add MUCS and make English test 1 hour")
**MUCS balanced part** (`scripts/mucs_balanced_build.py` → `experiments/mucs_balanced/`): from MUCS clips already in
`v2_pool` (all V2 rules passed; no new audio). Hindi = no English word, Hinglish = ≥ 2 English words and < 70 % English,
English = ≥ 70 % English words. All MUCS English is only 2.67 h (0.59 h fully English, many short lecture fragments),
so: hi 2.67 h / 1,786 clips / 486 groups, hinglish 2.67 h / 1,339 / 500, en 2.67 h / 1,546 / 336.

**Vaani English eval raised to 1 h** (`scripts/vaani_eval_en_1h.py` → `experiments/vaani/eval_en_1h/`): 1.00 h, 865 clips,
179 speakers (0 in Vaani train), 37 districts (Assam, Nagaland, Arunachal most), 75 % female. The 0.44 h version is kept.
Final Vaani eval = `experiments/vaani/eval/proposed_eval_manifest_v2.jsonl` (hi 1.0 / hinglish 1.0 / en 1.0 h).

**Combined training proposal (not packed):** Vaani 10/10/10 + NISP hi 2.51 / en 2.56 + MUCS 2.67/2.67/2.67
= **Hindi 15.2 h, Hinglish 12.7 h, English 15.2 h (43.1 h)**; every source holds ≥ 2 languages.

## 11. Owner listening review (2026-12-14)
60 Vaani samples: Hindi 20/20 accepted, Hinglish 20/20 accepted, English 19/20 accepted; en_09 had extra words
("stick is there") after a `<talking>` tag → dropped on owner instruction. Decisions:
`exports/vaani_samples/review_decisions_owner_2026-12-14.tsv`. Current training list:
`experiments/vaani/proposed_train_manifest_v2.jsonl` (hi 10.00 h / hinglish 10.00 h / en 9.999 h, sha256 8d291846…aeb8).
Other clips with talking tags (2–4 %) kept (owner dropped only en_09). NISP Hindi 10-sample review still open.
NISP Hindi 10-sample review (2026-12-14): 10/10 MATCH (owner: accept all) →
`exports/nisp_hi_samples/review_decisions_owner_2026-12-14.tsv`. All listening reviews complete.
