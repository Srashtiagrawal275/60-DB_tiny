# D6 manifest proposal: Common Voice India-accent English (2026-12-09)

**Status: PROPOSAL for owner review.**
- Nothing is packed. No `v1_d6_*` set exists, no config has been run, no training.
- Svarah was not read. People's Speech is not used; its draft files are unchanged.
- Built by `scripts/d6_cv_prepare.py`. Outputs are in `data/d6_cv/`:

| File | Contents |
|---|---|
| `d6_cv_train_manifest_PROPOSAL.jsonl` | Proposed D6 training list (5,790 items) |
| `cv_dev_PROPOSAL.jsonl` | Proposed Common Voice monitoring set (400 items) |
| `cv_train_audit.tsv` | One row per Common Voice training clip: signal + transcript checks |
| `removed_nptel.jsonl` | The 862 NPTEL clips taken out |
| `summary.json` | All numbers below |

## 1. Design (one controlled variable vs D4)

- D6 = the D4 training set (`v1_e2_train_clean`, 9.5 h) with half of the NPTEL English replaced by the same hours of Common Voice India-accent English.
- Total hours, English hours, Hindi and Hinglish are unchanged.
- Model, tokenizer, lr 1e-4, schedule, batch, augmentation, seed and validation sets are all identical to D4.

## 2. Exact source composition

| Language | Source | D4 (h) | **D6 proposal (h)** | D6 clips |
|---|---|---|---|---|
| en | NPTEL | 3.802 | **1.971** | 907 |
| en | **Common Voice 27.0, India accent** | 0 | **1.831** | 1,549 |
| hi | Kathbath | 2.212 | 2.212 | 1,425 |
| hi | Shrutilipi | 1.779 | 1.779 | 963 |
| hi-en | MUCS | 1.711 | 1.711 | 946 |
| **Total** | | 9.504 | **9.505** | 5,790 |

**NPTEL:**
- Per course, seeded (20261209), half of each course's hours are kept, with the same procedure as the earlier draft.
- 862 clips (1.831 h) are removed. All 47 courses are still present.

**Common Voice training part (1,549 clips, 1.831 h, 153 speakers):**
- Whole speakers only, gender-stratified, seeded.
- The 20 clips you reviewed and their speakers are always in training.
- Gender: 137 male / 16 female speakers; 1.551 h / 0.280 h (15 % female, same as the source).

## 3. Exclusions

| Stage | Excluded |
|---|---|
| Common Voice selection (v2 download) | down-votes > 0: 27,697 clips. > 15 s: 7. Over the 120 s per-speaker cap: 1,539. Not reached before the target: 81,919 |
| Common Voice v2 → D6 | **1 clip**: `common_voice_en_17246204.mp3`, broken text encoding in the transcript ("Thatâs what you get…"). Dropped rather than guessed |
| NPTEL → D6 | 862 clips (half per course, see above) |
| Other sources | none; identical to D4 |

## 4. Transcript handling

- **Common Voice:** the original sentence is kept in `raw_text`. The training text is tn-v1 (`normalize_for_asr`: NFC, lowercase, punctuation → space, apostrophe kept, whitespace collapsed). This is the same normalisation as all other sources.
- **Fix found during validation.** 13 Common Voice sentences use curly apostrophes (’). tn-v1 treats these as punctuation and splits words ("haven’t" → "haven t"). For Common Voice, curly apostrophes are converted to `'` before tn-v1, giving "haven't". After this fix:
  - no Common Voice training text contains characters outside a–z, space and apostrophe;
  - 0 unknown tokens and 0 digits.
- **Pre-existing, not changed:** 4 NPTEL transcripts in the base set contain the same split-contraction pattern. They are left as in D4 to keep one controlled variable.
- **Your review:** 20/20 clips are used. Only #4 changes words ("anyone" → "anybody"); the old text is kept in `text_before_review`. The other 7 CORRECT decisions give identical text after normalisation.
- **Repeated prompts:** Common Voice sentences are prompts read by several people. 310 sentences are read by 2 or more speakers in v2. This is normal for Common Voice; the audio differs by speaker.

## 5. Train / validation / test separation

| Check | Result |
|---|---|
| Common Voice speakers shared between training and the Common Voice monitoring set | **0** |
| Common Voice sentences identical to any validation/test transcript (v1_val, v1_val_clean, v1_test_pilot, pilot_v2_val, v1_e1_heldout60/60b) | **0** |
| Common Voice sentences identical to any other training transcript | 0 |
| Common Voice groups in validation/test sets | 0 |
| Svarah items in the manifest | **0** (Svarah not read; separate corpus and speakers) |
| People's Speech items in the manifest | 0 |
| Duplicate ids | 0 |
| Common Voice clip durations | 1.3–10.5 s (training limit is 20 s) |

**Proposed Common Voice monitoring set** (`cv_dev_PROPOSAL.jsonl`): 400 clips, 0.469 h, 39 speakers (34 male, 5 female).
- These are the leftover v2 speakers, so it is **speaker-disjoint** from training.
- It would only be *reported*, for example as an extra eval set. It would never be used for training, checkpoint selection or early stopping.
- **Caveat:** 132 of its sentences are also read, by other speakers, in the training part. It therefore measures new-speaker generalisation, not new-sentence generalisation.
- If you don't want this set, those 0.47 h would simply be unused.

The official D6 test remains the **complete Svarah test set**, scored only after training by a separate read-only script. The checkpoint-selection validation sets stay as in D4: `v1_val` and `v1_val_clean`.

## 6. Still needed before any training (each needs your approval)

1. **Pack the Common Voice audio:**
   - decode the MP3s to 16 kHz PCM;
   - create the packed set `v1_cv27_india_v2` (~0.27 GB on D:, 6 GB free);
   - fill in the offsets, then publish the index set `v1_d6_cv_train`.
2. **The D6 config,** shown as a diff against `configs/rc_d4_lr1e-4.yaml`: `train`, `out_dir`, and optionally the Common Voice monitoring set as an extra eval set.
3. **The read-only Svarah evaluation script** (D6 vs D4), with the pass criteria from `docs/D6_DESIGN_DRAFT.md` §4.

## Owner decisions requested

- **A.** Approve the composition: 1.831 h of Common Voice replacing 1.831 h of NPTEL. The alternative is using all 2.30 h and removing more NPTEL, i.e. 60 %.
- **B.** Approve the apostrophe fix and the 1 mojibake exclusion.
- **C.** Keep or drop the Common Voice monitoring set.
- **D.** Accept the 15 % female share, or gender-balance (which means fewer male clips).
