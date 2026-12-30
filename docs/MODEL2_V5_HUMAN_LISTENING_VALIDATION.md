# Model 2 V5: human listening validation of the cleaned dataset

**Status: IN PROGRESS. 1 of 204 sampled clips reviewed.** The 314.84 h / 181,525-clip cleaned dataset (`experiments/v5/model2_cleanup/candidate_train_manifest.jsonl`) stays a **candidate**. Nothing in this review changes the manifest, audio, transcripts, labels, model or checkpoints; any rule change below is a suggestion that needs explicit owner approval. The additional 383.7 h of new Vaani and English data are **not** covered here and need their own audit.

## 1. Sample and method

- 204 clips, 21.6 min of audio, fixed seed 20261220; 180 distinct speaker groups. One clip per speaker group and no repeated transcript; Shrutilipi's group field is its source shard and only 5 exist, so there the limit is one clip per 500-row block of a shard (speaker diversity for Shrutilipi is therefore limited and unknown).
- Inside each *kept* stratum, half the clips are random and half come from the worst-CER quartile (questionable but kept). Only the random half is used for the dataset-level estimate in section 8.
- Built by `scripts/v5_listening_sample.py`; reviewed with `scripts/v5_listening_review.py` (local page; model output, automated flags, the proposed decision and the stratum are hidden until the reviewer saves the first decision; clips shown in shuffled order). Report: `scripts/v5_listening_report.py`.
- Files: `experiments/v5/listening_validation/` (`review_sheet.csv`, `audio/`, `model_evidence_UNBLIND.csv`, `review_log.jsonl`).

| Stratum | Pool (clips) | Sampled |
|---|---|---|
| mucs_hien_kept_clean | 12,855 | 14 |
| mucs_hien_kept_endclip | 14,332 | 14 |
| mucs_hien_excl_absent_words | 1,255 | 8 |
| mucs_hien_excl_misaligned | 2,719 | 4 |
| mucs_hien_review_candidate | 598 | 6 |
| mucs_en_relabelled_hien | 855 | 16 |
| mucs_en_kept_en | 202 | 10 |
| mucs_en_excl_ambiguous | 160 | 4 |
| shrutilipi_kept_clipped | 14,201 | 16 |
| shrutilipi_kept_clean | 1,587 | 6 |
| shrutilipi_excl_distorted | 1,405 | 6 |
| nptel_kept_clean | 6,524 | 10 |
| nptel_kept_clipped | 5,373 | 10 |
| nptel_excl | 1,515 | 6 |
| vaani_hi | 8,920 | 8 |
| vaani_hien | 5,911 | 8 |
| vaani_en | 9,775 | 8 |
| kathbath | 24,278 | 7 |
| nisp | 10,064 | 7 |
| cv | 42,188 | 7 |
| indicvoices | 16,955 | 4 |
| norm_en | 2,110 | 13 |
| norm_hi | 5,395 | 12 |

## 2. Decisions

| Accept | Reject | Needs correction | Needs second review | Reviewed |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |

Reviewers: Srashti Agrawal.

## 3. Source-wise results

| Source | Reviewed | Accept | Reject | Needs corr. | 2nd review | Transcript wrong | Minor errors |
|---|---|---|---|---|---|---|---|
| hien_mucs_v1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 |

## 4. Error rates (all reviewed clips; 'unsure' answers left out of the denominator)

- **Transcript mismatch (clearly wrong):** 0/1 = **0.0 %** (95 % CI 0–79 %); unsure 0.
- Transcript wrong **or** minor errors: 1/1 = **100.0 %** (95 % CI 21–100 %).
- **Language-label error:** 0/1 = **0.0 %** (95 % CI 0–79 %); unsure 0.
  - of which MUCS 'English' relabelled to Hinglish: n/a (0 answered).
- **Script error:** 1/1 = **100.0 %** (95 % CI 21–100 %); unsure 0.
- **Normalisation error** (clips whose spelling was changed): n/a (0 answered); unsure 0.
  - norm_en: n/a (0 answered).
  - norm_hi: n/a (0 answered).

## 5. Clipping and distortion detectors vs the listener

| Detector flag | Answered | TP | FP | FN | TN | Accuracy | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| start_cut | 1 | 0 | 0 | 0 | 1 | 100 % | n/a | n/a |
| end_cut | 1 | 0 | 1 | 0 | 0 | 0 % | 0 % | n/a |
| distortion (any) | 1 | 0 | 0 | 0 | 1 | 100 % | n/a | n/a |
| distortion (severe) | 1 | 0 | 0 | 0 | 1 | 100 % | n/a | n/a |

TP = detector flagged and listener heard it; FP = flagged but listener did not; FN = missed by the detector.

## 6. Does each cleanup rule agree with the listener?

Agreement: proposal *keep* vs listener *accept*, proposal *exclude* vs listener *reject*. 'Needs correction' counts as not usable as-is; 'second review' is left out. A rule is marked **REVIEW RULE** when disagreement is at least 25 % with at least 4 decided clips.

| Stratum | Proposal | Decided | Agree | Disagree | Disagreement | Flag |
|---|---|---|---|---|---|---|
| mucs_hien_review_candidate | needs_person | 1 | 1 | 0 | 0 % |  |

## 7. Should the cleanup rules change?

No rule crossed the 25 % disagreement threshold. On this sample the proposed rules hold; the small per-stratum counts mean this is evidence, not proof (see the confidence intervals above).

## 8. Rough dataset-level estimate (random picks in kept strata only, weighted by stratum size)


## 9. Clips rejected or needing correction / second review

| # | Clip | Stratum | Decision | Comment |
|---|---|---|---|---|
| 042 | `hien_mucs_v1:data/train-00019-of-00023.parquet:380` | mucs_hien_review_candidate | needs_correction | Sabhi word is pronunciation wrong |

## 10. Approval boundary

The manifest is unchanged. Approving the dataset, or changing any rule above, needs an explicit owner decision; after that a new manifest would be written to a new file, never over the candidate.
