# E6 results: resume E5 for about 3 more passes (293 h pool)

Date: 2026-12-08 · Run dir: `experiments/diag/e6_resume_e5_3pass_pool293` · Config: `configs/e6_resume_e5_3pass_pool293.yaml`

## 1. Outcome in one paragraph

E6 resumed E5 `last.ckpt` at update 3,000 and **stopped at update 11,000 after 119 min**. Two stops fired at the same eval: the collapse stop (distinct-output and blank-% indicators, 2 consecutive evals) and the word gate (**FAIL**: clean CER 0.994, 0 % real ≥4-char words; the thresholds were CER < 0.6 and ≥ 20 %).

- **Updates 3,500 to 10,000:** the model did not collapse, but it did not improve either. Clean CER moved between 0.735 and 0.851, with the best value at u4500.
- **Updates 10,000 to 10,500:** it collapsed to near-constant output.
- **Cause of the collapse:** gradient and fp16 instability that grew over the run, mainly in the convolutional subsampling front-end, while the learning rate stayed at its peak.
- **Before the collapse:** the model was underfitting. At u7000, training-set CER (0.775) was the same as validation CER (0.775).

As required, the 361 h run was **not** started.

## 2. Constraints honoured

| Constraint | Status |
|---|---|
| Resume E5 last.ckpt at u3000 | Yes. Model, optimizer, AMP scaler, step counters and torch RNG were restored. |
| Same 293 h pool (`v1_clean_pool`, 154,615 clips) | Yes. The sha256 of the train ids in batch_order matches E5. |
| Architecture, tokenizer, optimizer, LR schedule, augmentation, sampler unchanged | Yes. Only out_dir and the stop, milestone, word-emergence and word-gate settings differ from the E5 config. |
| No dataset or transcript changes | Yes. The 25 NPTEL editorial-mark clips stayed in training unchanged; the proposal was only written to a file. |
| Not bit-identical | **Recorded.** The augmentation generator (speed perturbation and SpecAugment) re-seeds on resume. The batch order is the same, but the augmentation draws differ from an uninterrupted run. |
| Collapse detection on | Yes, and it fired at u11000. |
| Max about 2.7 h | 119 min used. |
| Milestones, predictions and logs saved | ckpt_u005000, u007000, u009000 and u011000; collapse_u011000.ckpt; best.ckpt (u4500, v1_val 0.8006); last.ckpt; eval_hyps/ for every eval; train_log, diag_log, batch_order/ |
| No automatic start of the 361 h run | Not started. |

The passes are about 3,870 updates each. Pass 1 of E6 ended near u7,000 and pass 2 near u11,000. The run stopped before pass 3.

## 3. Per-eval metrics (v1_val_clean, greedy CTC)

| Update | Pass | Clean CER | CER en / hi / hi-en | WER | Distinct | Empty | Blank % | tv layer12 / layer6 | Real ≥4-char words (count) | v1_val CER |
|---|---|---|---|---|---|---|---|---|---|---|
| 3,000 (E5 end) | – | 0.739 | 0.71 / 0.72 / 0.78 | 1.107 | 99.7 % | 0 % | 76.5 % | 0.67 / – | 1.3 % | – |
| 3,500 | 0 | 0.772 | 0.72 / 0.77 / 0.82 | 1.055 | 98.3 % | 0.0 % | 79.2 % | 0.65 / 0.65 | 2.1 % (680) | 0.839 |
| 4,000 | 1 | 0.800 | 0.72 / 0.79 / 0.89 | 1.030 | 96.9 % | 0.1 % | 81.5 % | 0.64 / 0.68 | 0.0 % (803) | 0.881 |
| **4,500** | 1 | **0.735** | 0.69 / 0.74 / 0.78 | 1.094 | 99.8 % | 0.0 % | 71.9 % | 0.65 / 0.67 | 10.6 % (1429) | **0.801** (best) |
| 5,000 | 1 | 0.748 | 0.73 / 0.74 / 0.77 | 1.075 | 99.6 % | 0.0 % | 77.6 % | 0.67 / 0.63 | 0.7 % (452) | 0.809 |
| 5,500 | 1 | 0.762 | 0.71 / 0.76 / 0.81 | 1.050 | 99.5 % | 0.0 % | 79.1 % | 0.66 / 0.75 | 0.2 % (575) | 0.823 |
| 6,000 | 1 | 0.748 | 0.71 / 0.74 / 0.80 | 1.078 | 99.8 % | 0.0 % | 76.6 % | 0.67 / 0.67 | 13.2 % (598) | 0.818 |
| 6,500 | 1 | 0.806 | 0.75 / 0.81 / 0.86 | 1.023 | 97.9 % | 0.0 % | 85.1 % | 0.68 / 0.74 | 0.0 % (216) | 0.862 |
| **7,000 (≈ end pass 1)** | 1 | 0.775 | 0.75 / 0.76 / 0.82 | 1.018 | 99.7 % | 0.0 % | 81.8 % | 0.68 / 0.65 | 0.0 % (676) | 0.845 |
| 7,500 | 1 | 0.806 | 0.75 / 0.84 / 0.83 | 1.019 | 96.0 % | 0.0 % | 83.2 % | 0.65 / 0.58 | 0.0 % (370) | 0.886 |
| 8,000 | 2 | 0.810 | 0.80 / 0.82 / 0.81 | 1.002 | 92.0 % | 0.0 % | 84.9 % | 0.71 / 0.31 | 0.0 % (42) | 0.866 |
| 8,500 | 2 | 0.780 | 0.80 / 0.77 / 0.78 | 1.023 | 98.3 % | 0.0 % | 81.8 % | 0.72 / 0.70 | 0.0 % (27) | 0.818 |
| 9,000 | 2 | 0.833 | 0.78 / 0.88 / 0.85 | 1.000 | 87.8 % | 0.0 % | 86.4 % | 0.68 / 0.69 | 0.0 % (349) | 0.909 |
| 9,500 | 2 | 0.789 | 0.72 / 0.83 / 0.82 | 1.037 | 88.2 % | 0.0 % | 79.9 % | 0.67 / 0.58 | 0.0 % (65) | 0.887 |
| 10,000 | 2 | 0.851 | 0.82 / 0.86 / 0.87 | 0.995 | 79.4 % | 0.0 % | 88.7 % | 0.70 / 0.68 | 0.0 % (1) | 0.910 |
| 10,500 | 2 | 0.994 | 0.99 / 1.00 / 0.99 | 1.000 | 0.1 % | 0.0 % | 99.3 % | 0.43 / **0.03** | 0.0 % (0) | 0.993 |
| **11,000 (≈ end pass 2)** | 2 | 0.994 | 0.99 / 1.00 / 0.99 | 1.000 | 0.1 % | 0.0 % | 99.3 % | 0.56 / **0.02** | 0.0 % (0) | 0.993 |

The pass column is the sampler epoch index. Epoch 0 is the end of E5's first pass.

**Word emergence:** the share of real words never passed 13.2 %. It also bounced between about 0 % and 13 % from one eval to the next, which looks like noise rather than learning. **Word gate at end of pass 2:** FAIL. Even the best eval (u4500: CER 0.735, 10.6 % real) would have failed both thresholds.

**Training loss** (CTC, logged at each 1k-update mark): 4k 3.04 · 5k 3.02 · 6k 2.97 · 7k 3.03 · 8k 3.15 · 9k 3.18 · 10k 3.38 · 11k 3.52. The loss reached its lowest point near u6000 and then **rose**.

## 4. Why it collapsed (confirmed evidence)

1. **Gradient clipping became more frequent over the run.** The table counts logged records with a pre-clip norm above 5.0, per 1k updates.

   | Updates | E5 (0–3k) | 3–4k | 4–5k | 5–6k | 6–7k | 7–8k | 8–9k | 9–10k | 10–11k |
   |---|---|---|---|---|---|---|---|---|---|
   | Clipped records | 0 | 0 | 1 | 0 | 2 | 5 | 10 | 9 | 5 |

   Pre-clip norms reached **42**. Per-group norms showed the spikes mostly in the `subsampling` group (17–40) and in conformer block_01.
2. **fp16 overflows.** The AMP loss scale fell from 131,072 to **256**. Repeated halvings between about u4,950 and u9,900 mean steps were being skipped because of inf/NaN gradients.
3. **The collapse started in the middle layers.** Layer-6 time-variation fell from about 0.70 to 0.03 around u10,250, with a warning dip to 0.31 at u8000. Layer-12 time-variation alone (0.43–0.56) would not have triggered the stop. Distinct output and blank % did.
4. **The learning rate never decayed.** The 40-pass cosine schedule left the LR at 2.48e-4 at u11000, about 99 % of its peak.
5. **Data order is not the cause.** The language and source mix per batch stayed normal throughout (the same bucket sampler as E5).
6. **Underfitting, not overfitting.** CER on a sample of training clips from ckpt_u007000 was **0.7745** (en 0.746, hi 0.756, hi-en 0.821), the same as validation (0.775). ckpt_u011000 scored 0.994 on the training sample as well. The model cannot fit its own training data beyond about 0.77 CER. E2, Test 4 and the pilot Conformer all levelled off at about 0.77 too.

**Ruled out:**
- Data ordering.
- Digital-silence features. After CMVN, log(power + 1e-6) is only about −2.3σ, so these frames are not extreme inputs.
- Overfitting.

## 5. Hypotheses (not yet tested)

- **H1 (most likely):** a constant 2.5e-4 learning rate with no norm between the two stride-2 front-end convolutions lets the front-end weights grow. That produces larger activations, then fp16 overflow, then noisy updates, and finally the collapse.
- **H2:** the plateau at 0.77 has the same cause. The optimizer runs too hot to settle into a lower minimum, so the plateau is limited by optimization, not by model capacity or data.
- **H3:** fp16 itself contributes beyond the skipped steps, through reduced precision in the front-end or attention.

## 6. Proposed next experiments (one variable each; none started; each needs approval)

| ID | Change (only this) | Start from | Cost | Tests |
|---|---|---|---|---|
| **E7a (recommended first)** | LR schedule: `schedule_epochs` about 4, so the cosine actually decays (≈2.1e-4 at 5k, reaching the 5 % floor by about 15k) | E6 `ckpt_u005000` (healthy, CER 0.748) | ≤ 2.7 h | H1/H2: does a decaying LR stop the instability and break the 0.77 plateau? |
| E7b | AMP off (fp32), everything else as in E6 | `ckpt_u005000` | about 1.6–2× slower | H3 |
| E7c | Gradient clip 5.0 → 1.0 | `ckpt_u005000` | ≤ 2.7 h | Whether tighter clipping alone is enough |
| E7d | Add a norm layer between the front-end convolutions | needs a fresh start | full rerun | **Architecture change**, so this needs separate approval |

Same instrumentation, collapse stop and word gate as E6 for all of these. Suggested gate for E7a: by u11000, clean CER < 0.6 and at least 20 % real words. If E7a only improves stability but CER stays at about 0.77, the next lever is model capacity or front-end design, not more data.

## 7. Full-training readiness

**No-go** for the 361 h run in its current configuration. The collapse would repeat: the run is longer and the LR stays high even longer. `docs/FULL_TRAINING_READINESS.md` will be written after the owner's decision on section 6.

## 8. Items still waiting on the owner

- 25 NPTEL editorial-mark clips: the exclusion-only manifest is at `data/exclusions/proposed_nptel_editorial_2026-12-08.tsv` (0.079 h, all in the 293 h pool). It has **not** been applied.
- Manual review of `exports/iv_audit_100/review.tsv`, plus the Shrutilipi-clipping, MUCS-silence and NPTEL-editorial listening packs.
