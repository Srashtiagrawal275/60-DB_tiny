# E5 results — shuffled length buckets vs SortaGrad on the 293 h clean pool, 2026-12-08

Run `experiments/diag/e5_bucket_shuffle_pool293` (config `configs/e5_bucket_shuffle_pool293.yaml`, plan
`docs/E5_EXPERIMENT_PLAN.md`), 14:23–15:08, 44.5 min, stopped by `stop_after_updates: 3000` as approved.
Exited normally, empty stderr. Training set, model, tokenizer, optimizer, LR curve, augmentation and validation
identical to the failed check run (`docs/FULL_CHECK_REPORT.md`); only the data ordering differs.
Same start: update-0 evaluation identical to the check run (clean CER 1.0272, per-language values equal).

## Verdict

* **Collapse: resolved in this comparison (confirmed).** Every collapse and stability criterion passes; the
  check run failed all of them at the same updates with the same data, model and LR.
* **"Meaningful transcripts": not yet (confirmed).** At update 3,000 (0.78 of one pass) the output is still
  character-level babble in the right script; CER 0.739 is the same level E2 reached on 9.5 h.
* Formal criteria at update 3,000 (v1_val_clean): macro CER < 0.77 and falling ✔ (0.739, from 0.805);
  each language < 0.90 ✔ (0.71 / 0.72 / 0.78); ≥ 50 % distinct ✔ (99.7 %); blank frames < 95 % ✔ (76.5 %);
  layer-12 time-variation ≥ 0.3 and not falling ✔ (0.67); gradients stable ✔ (0 clipped, 0 non-finite);
  meaningful decoded transcripts ✘. → **E5 fixes the collapse but does not yet show transcription.**

## 1. Validation (v1_val_clean, greedy CTC; decision set)

| Update | Check run CER | E5 CER | E5 en / hi / hi-en | E5 WER | E5 distinct | E5 empty | E5 one-token | E2 CER (9.5 h) |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.027 | 1.027 | 1.015 / 1.047 / 1.019 | 1.000 | 100 % | 0 % | 0 % | 1.026 |
| 500 | 1.000 | 0.999 | 1.000 / 1.000 / 0.998 | 1.000 | 1.5 % | 41.2 % | 23.5 % | 1.000 |
| 1,000 | 0.997 | 0.994 | 0.985 / 1.000 / 0.996 | 0.994 | 1.5 % | 44.5 % | 28.6 % | 0.767 |
| 1,500 | 0.990 | **0.792** | 0.732 / 0.845 / 0.801 | 1.011 | 97.8 % | 0 % | 0.1 % | 0.772 |
| 2,000 | 0.982 | 0.798 | 0.731 / 0.809 / 0.853 | 1.000 | 98.9 % | 0 % | 0.1 % | 0.808 |
| 2,500 | 0.982 | 0.805 | 0.728 / 0.871 / 0.817 | 1.018 | 98.0 % | 0 % | 0.2 % | 0.829 |
| 3,000 | 0.997 | **0.739** | **0.711 / 0.723 / 0.783** | 1.107 | 99.7 % | 0 % | 0.0 % | 0.768 |

Check run at 3,000: 0.06 % distinct, 100 % one-token outputs ("अ"). `v1_val` (best-checkpoint set): E5 0.814
at 3,000 (best 0.810 at 1,500); check run 0.997.

## 2. Encoder, output layer, gradients

| Update | Check run layer-12 time-var / blank % | E5 time-var / blank % | E2 time-var / blank % |
|---|---|---|---|
| 500 | 0.08 / 100 | 0.23 / 91.8 | 0.18 / 97.2 |
| 1,000 | 0.24 / 99.3 | 0.30 / 98.6 | 0.55 / 77.9 |
| 1,500 | 0.15 / 99.2 | 0.57 / 82.2 | 0.65 / 79.0 |
| 2,000 | 0.21 / 98.6 | 0.63 / 82.2 | 0.65 / 82.4 |
| 2,500 | 0.21 / 98.2 | 0.63 / 82.3 | 0.65 / 84.7 |
| 3,000 | 0.13 / 99.3 | 0.67 / 76.5 | 0.66 / 78.5 |

E5 time-variation 2,000–3,000: 0.63, 0.59, 0.63, 0.61, 0.67 (stable). Gradients (60 logged updates to 3,000):
E5 0 clipped, 0 non-finite, 0 AMP skips, max pre-clip norm 4.9; check run 10 clipped, max 11.0; E2 2 clipped.
Collapse checks at 2,000 / 2,500 / 3,000: no indicator pair hit (streak 0).
Training CTC loss at 1,000: E5 3.32 vs check run 3.72 (same LR at every update).

## 3. Actual batch composition (logged during training)

| | Pool share | E5: range over the 60 windows of 50 updates | Check run: same windows (reconstructed from its sorted order) |
|---|---|---|---|
| en | 45.0 % | 39.0–53.0 % (mean 45.2) | 0–86.9 % |
| hi | 25.1 % | 20.4–31.2 % (mean 24.9) | 0–70.1 % |
| hi-en | 29.9 % | 21.7–35.4 % (mean 29.8) | 0.1–100 % |

E5 sources per window: NPTEL 39–53 %, MUCS 22–35 %, Kathbath 10–17 %, Shrutilipi 8–14 %. Sampler (epoch 0,
actual training list): 7,722 micro-batches, 1.6 % padding, 22.6 % of batches ≥ 90 % one language, longest run of
same-majority-language batches 10 (check run pass 0: 94.6 % and 319). Audio processed by update 3,000: 227.9 h.
Exact batch order: `batch_order/epoch000.json`. Speed 0.82 s/update (CPU audit jobs ran in parallel).

## 4. Decoded predictions at update 3,000 (all 1,691 in `eval_hyps/u003000_v1_val_clean.json`)

| Lang | Reference | E5 hypothesis |
|---|---|---|
| hi | फिर भी बुमराह की अहम पारी का अंत | इ क क का के कक क कक के क |
| en | so this integral is saying sum over all of these currents … | so te a tee e a e e an a a a e a e ea e e e e |
| hi-en | आप file type option के करीब प्रदर्शित odf text document … | अ  क  क   कर क  क ह   कर  क कर    क कर |

Only 1.3 % of predicted words with ≥ 4 characters exist anywhere in the validation references. The model has
learned script/language identity, word-boundary rhythm and frequent characters — not words. WER > 1 (insertions).

## 5. Confirmed vs hypothesis

Confirmed (same data, model, init, LR, augmentation; one changed variable):
1. With the old ordering the 293 h run collapses (encoder time-variation ≤ 0.24, ~99 % blank, one output for all
   clips); with shuffled length buckets it does not (0.57–0.67, 76–82 % blank, 98–100 % distinct, all three
   languages learning from update 1,500).
2. The old first pass was language-blocked (windows of 0–100 % one language); E5's windows stay within ±8 points
   of the pool mix.
3. E5 gradients are calmer (0 vs 10 clipped).
4. At 3,000 updates E5's CER (0.739) matches E2 on 9.5 h (0.768) and the output is still sub-word babble.

Not established:
* Which part of the ordering change is responsible (SortaGrad off vs. within-bucket mixing). Not needed for the
  recipe — both are part of the new sampler.
* That the model will go beyond babble on this data, or that a 40-pass 361 h run stays stable. E5 covers 0.78 of
  one pass. Hypothesis: character-level words need several passes; E2's plateau came from 25 repeats of only 9.5 h.
* The 497 h V1 runs used SentencePiece and noisier sources; E3 showed spm512 collapses even on 9.5 h, so the
  SortaGrad finding does not clear SentencePiece.

## 6. Does the evidence support the shuffled-bucket sampler as the solution?

**As the fix for the large-data collapse: yes**, within what one controlled run can show — it is the only
difference between a run that collapsed in every measure and one that recovered in every measure, and the
mechanism (language-blocked, length-sorted stream) is visible in the logged batch composition.
**As proof that full-data training will reach usable accuracy: no** — that needs a longer run.

Proposed next step (needs approval; not started): **E6 = continue E5 from its `last.ckpt` on the same 293 h pool
and recipe** (resume restores weights, optimizer, AMP scaler, loop position and torch RNG; the augmentation
generator restarts from the seed, as in every earlier resume, so it is not bit-identical to an uninterrupted run;
the LR curve is already shaped for 40 passes; only `stop_after_updates` would be raised), e.g. 3 more passes (~11,600 updates,
~2.7 h), with the collapse stop on and a word-emergence check per pass (CER < 0.6 and ≥ 20 % of ≥ 4-char hypothesis
words real by end of pass 2). This isolates "more passes" with no data change. Only then the full run on
`v1_clean_pool_hi143_v2` (361 h), which adds the new Hindi as its own change.

Artifacts: milestone checkpoints 0/1k/2k/3k, best.ckpt (1,500 on v1_val), last.ckpt (3,000, resumable), all
predictions every 500 updates, diag_log (representations, gradients, sampler, collapse checks), train_log
(loss, LR, language/source shares, audio hours), batch order.
