# D6 design (DRAFT, not approved, not run): a second English source to break the NPTEL shortcut

**Status:** draft for owner review. No data set, config or checkpoint has been created. Waiting on:
- (1) the owner's listening review of the 20 People's Speech samples (`exports/ps_filtered_samples/review.tsv`, rules in `REVIEW_RULES.md`);
- (2) the open data-volume decision in §3.

## 1. Question and hypothesis

D7 showed that the model's "English" is an NPTEL-recording detector. On unseen English (Svarah, People's Speech) it writes Devanagari, with a Latin share of only 2–7 %.

**Hypothesis:** if English training audio comes from two recording sources, the model must recognise English from the speech, not the channel. On Svarah, which is never trained on, it should then write English letters.

## 2. Design (one controlled variable)

- **Control:** D4, which already exists (`configs/rc_d4_lr1e-4.yaml`): E2's 9.5 h clean set with lr 1e-4.
  - English in it: 3.80 h of NPTEL only.
- **D6:** identical to D4 except the English part of the training set:
  - **half of the NPTEL English (about 1.9 h, seeded, spread across courses) is replaced by about 1.9 h of People's Speech;**
  - total English hours, total hours, Hindi and Hinglish are all unchanged.
  - This keeps data size equal, so the only change is the English source mix.
- Everything else is the same as D4: model, tokenizer, lr 1e-4, warmup, schedule, 25 passes, batch, augmentation, AMP, seed, milestones, validation sets.
- **People's Speech is training-only.** Its clips come from the v1_train series, which have no overlap with any validation or test set.

## 3. Which People's Speech clips (OPEN: needs owner decision)

D6 needs about 1.9 h of People's Speech, roughly 460 clips of about 15 s. The 20 reviewed clips are about 5 minutes. Options:
- **(a) The review as a quality gate.** Use the filtered candidate pool (`data/ps_candidate_2026-12-09.jsonl`: 3,519 clips, 14.1 h). REJECTed reviewed clips are dropped, and CORRECTed ones use the corrected text. If more than 25 % of the 20 are REJECT, the pool is judged unsuitable and D6 is not built.
- **(b) Review more clips.** Up to about 460 clips, which is several hours of listening, so that D6 uses only manually verified People's Speech.
- **(c) A smaller D6.** Replace less NPTEL, e.g. about 0.5 h of People's Speech (about 120 clips to review). This is a weaker test.

## 4. Evaluation (fixed before training; read-only, after training)

- **Primary (owner requirement):** the **complete Svarah test set** `v1_test_svarah` (6,201 clips, 9.53 h).
  - Never trained on, never used for checkpoint selection, never used for early stopping.
  - Scored only after training by a separate read-only script, on D6 **and** D4 at the same updates.
- **D6 PASS (Svarah, u3000):**
  - Latin share on speech frames ≥ 80 % (D4: 4.1 % on a 400-clip sample);
  - and ≥ 80 % of hypotheses mostly Latin (D4: 2.0 %).
- **Secondary:**
  - on Svarah: own transcript > other ≥ 60 %, reversal penalty ≥ 0.2, and CER compared with D4;
  - on NPTEL held-out courses: English must not get worse than D4;
  - Hindi and Hinglish own > other and reversal penalty should be unchanged within noise.
- **Also measured:** Q1 front-end metrics (D2/D3 tools) and the channel index.

## 5. Isolation

- Outputs go to `experiments/rootcause/d6_*` and a new index-only packed set (audio stays in the existing .pcm files).
- No existing set, manifest or checkpoint is modified, and Svarah is not touched.
- The final config will be shown as a diff against D4 before any training.

## 6. Data preparation status (2026-12-09, owner-approved: review + data preparation only)

- `scripts/d6_prepare.py` builds the inspection files in `data/d6/`. Current run: **DRAFT**, because the 20 review decisions are not filled in yet.
  - **NPTEL:** 1.831 h removed, half of each course's hours. All 47 courses are kept.
  - **People's Speech:** **459 clips, 1.834 h**, from 109 series (at most 5 clips per series).
  - **Hours by language:** en 3.805 / hi 3.991 / hi-en 1.711, against the base 3.802 / 3.991 / 1.711.
  - **Checks:** 0 series overlap with any validation or test set, 0 Svarah items, 0 duplicate ids, 0 unknown tokens.
- **Transcript audit** (`data/d6/ps_selected_audit.tsv`, one row per People's Speech clip):
  - 122 clips flagged CHECK. They contain a word seen only once in all 26k People's Speech transcripts; most are real rare words (astrobiologist, polamalu), a few look like spelling errors (itrate, creat, meterological).
  - 77 clips have repeated adjacent words (e.g. "the the"), usually disfluencies.
  - 88.9 % start mid-speech and 64.1 % end mid-speech.
- After the owner fills in `review.tsv`, rerunning the script applies the decisions:
  - REJECT clips are dropped; CORRECT clips use the corrected text (tn-v1 normalised, original kept in `text_before_review`).
  - The rest of the 1.83 h is filled by the same seeded series round-robin.
  - The gate: STOP if REJECT > 25 %.
- `--publish`, which creates the packed index set `v1_d6_train`, refuses to run unless the gate is PASS, and is only to be used after the owner approves.
- **Config draft:** `configs/rc_d6_ps_english.yaml`. Its diff against D4 is only `train: v1_d6_train` and `out_dir`.
- **Still to write before approval:** the read-only Svarah evaluation script for D6 vs D4.
