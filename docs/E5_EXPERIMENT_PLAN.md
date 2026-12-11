# E5 experiment plan — training-data ordering on the 293 h clean pool (PREPARED, NOT RUN)

Status 2026-12-08: code, config and checks are ready; **E5 has not been started and waits for owner approval.**
Config: `configs/e5_bucket_shuffle_pool293.yaml`. Baseline for comparison: the failed full-data check run
(`docs/FULL_CHECK_REPORT.md`, `configs/full_check_codepoint_pool293.yaml`).

## 1. Implementation inspection (confirmed in source code)

| Claim | Status | Evidence |
|---|---|---|
| `sortagrad: true` runs the entire first pass globally sorted shortest→longest | **Confirmed** | `src/training/train.py` (epoch loop): `sorta = sortagrad and epoch == 0` → `duration_batches(..., shuffle=not sorta)`; with `shuffle=False` the order is `sorted(by length)` and batch order is not shuffled |
| Shuffling starts at epoch 1 (= after ~3,789 updates on the 293 h pool; 123 on E2's 9.5 h set) | **Confirmed** | same line; epoch 0 only. Both 497 h V1 runs logged `"epoch": 0` to the end (6,000 / 4,200 updates) |
| The shuffled sampler (epoch ≥ 1) mixes languages inside batches | **Refuted** | `duration_batches(shuffle=True)` shuffles inside 64-clip windows and then re-sorts each window by length, so only clips of *identical* length swap. Lengths are 10 ms-quantized (1,201 distinct values for 154,615 clips) and MUCS clips are 99 % "whole seconds + 0.55 s", so batches are runs of one source: **89.3 % of micro-batches are ≥ 90 % one language** (E2's 9.5 h set: 30.0 %). Batch order is shuffled, so the stream is mixed only at batch level |
| The sampler balances languages or sources | **No** | no language/source weighting anywhere; composition follows clip lengths |
| Batches respect the audio budget | Confirmed | padded size (longest clip × count) ≤ `batch_seconds` (144 s) per micro-batch, 2 micro-batches per update |

So the check run spent all 3,000 updates in a pass where 94.6 % of micro-batches were ≥ 90 % one language and
the language changed in long blocks (up to 319 consecutive micro-batches with the same majority language;
one 150-update stretch was 99.4 % Hinglish).

## 2. The single changed variable: data ordering

| | Check run (failed) | E5 |
|---|---|---|
| `sortagrad` | true (whole first pass sorted) | **false** |
| sampler | `duration_batches` | **`bucket_batches`** (new, opt-in: `sampler: bucket`) |
| bucket | 64-clip windows, re-sorted | **2,048 consecutive-length clips, shuffled inside, not re-sorted** |
| batch order | sorted (pass 0) | **shuffled from update 0** |
| reshuffle each epoch | from epoch 1 | **every epoch** (seed = 1234 + epoch) |
| language/source weights | none | **none** (requirement 6: no equal-language sampling) |

`bucket_batches` (`src/data/packed.py`): sort by length → buckets of 2,048 clips → shuffle inside each bucket →
cut batches inside the bucket with the unchanged padded-budget rule → shuffle all batches. Bucket size chosen
by measurement on the pool (padding vs mixing):

| bucket_clips | micro-batches | padding | batches ≥ 90 % one language |
|---|---|---|---|
| current sampler | 7,579 | 0.0 % | 89.3 % |
| 256 | 7,922 | 0.2 % | 59.1 % |
| 1,024 | 7,695 | 0.8 % | 27.5 % |
| **2,048** | **7,730** | **1.5 %** | **22.0 %** |
| 4,096 | 7,870 | 3.1 % | 15.2 % |

Measured sampling statistics of the actual first pass (seed 1234):

| | updates/pass | padding | ≥ 90 % one-language batches | longest same-language run | worst 150-update window |
|---|---|---|---|---|---|
| Check run, pass 0 (sorted) | 3,789 | 0.02 % | 94.6 % | 319 micro-batches | 99.4 % one language |
| E5 epoch 0 | 3,865 | 1.52 % | 22.0 % | 11 | 50.0 % (en; global en share 45 %) |
| E5 epoch 1 | 3,865 | 1.52 % | 22.1 % | 13 | 49.0 % |

## 3. What stays identical (proof)

1. **Config diff** (comments excluded) vs `configs/full_check_codepoint_pool293.yaml`:
   ```
   - out_dir: experiments/diag/full_check_codepoint_pool293
   + out_dir: experiments/diag/e5_bucket_shuffle_pool293
   - sortagrad: true
   + sortagrad: false
   + sampler: bucket
   + bucket_clips: 2048
   + batch_stats: true                      # read-only instrument
   + collapse_stop: {set: v1_val_clean, from_update: 2000, min_indicators: 2, consecutive: 2,
   +                 distinct_pct_below: 5.0, blank_pct_above: 97.0, timevar_below: 0.25}   # read-only until it stops
   ```
   Unchanged: model `h_v1_4x` (19.63 M params), tokenizer artifact `tokenizers/cp_test4_v1.json` (101 ids,
   blank id 0), CTC-only loss, AdamW lr 2.5e-4 / wd 0.01, warmup 1,500, cosine over 40 passes, clip 5.0,
   batch 144 s × 2, max clip 20 s, speed perturbation 0.9/1.0/1.1, SpecAugment (2×27 freq, 5×5 % time),
   AMP, seed 1234, CMVN from 500 training clips, eval every 500 on `v1_val` + `v1_val_clean`, greedy CTC
   decoding, milestones 0/1k/2k/3k/4k, 70-minute cap.
2. **LR curve is identical**: the schedule length is still computed from the old sampler's batch count
   (`n_batches = len(duration_batches(..., shuffle=False))`), not from the new sampler (3,865 vs 3,789 updates
   per pass would otherwise shift the cosine). Initial weights and CMVN do not depend on the sampler.
3. **Old configs are unaffected** (bit-for-bit, CPU, deterministic; `experiments/diag/verify_e5/RESULT.txt`):
   yesterday's verification run C re-run with today's code (run D) matches C in every training record,
   evaluation record, model tensor, optimizer state, scaler, loop state and RNG state.
4. **The new instruments do not change training**: run E = config C + `batch_stats` + an always-logging
   `collapse_stop` matches C in all model/optimizer/RNG/evaluation state and in every training record once the
   three new log fields (`audio_hours_session`, `lang_share`, `source_share`) are removed.
5. Unit tests: `tests/test_phase3_training.py` adds `test_bucket_batches_cover_all_budget_seeded` (every clip
   exactly once, budget respected, reproducible per seed, different per epoch, batches stay inside one length
   bucket) and `test_index_only_packed_set`. All suites pass (39 + 25 tests).

Inherent to the ordering change (cannot be held fixed): which clips meet which speed-perturbation factor and
SpecAugment mask (those random draws are per batch, in the same sequence).

## 4. Data

Training: `v1_clean_pool` (index-only; built by `scripts/full_make_pool.py`) — 154,615 clips / 293.45 h before
the 20 s cap; the trainer keeps 154,120 clips / 293.2 h (as in the check run).

| Language | Source | Hours |
|---|---|---|
| hi | Kathbath (minus 8 reserved validation speakers) | 39.15 |
| hi | Shrutilipi v1 (5 shards) | 34.51 |
| en | NPTEL ≤ 3 h/course (minus 4 reserved validation courses) | 132.12 |
| hi-en | MUCS (minus validation and official-test speakers) | 87.66 |

Checked disjoint (clip ids and speaker/course/shard groups) from `v1_val`, `v1_val_clean` and all five test sets.
The owner-approved extra Hindi (Shrutilipi v2, filtered IndicVoices) is **not** used in E5, to keep data fixed.

Validation (unchanged from E2/E3/check run):
* `v1_val_clean` — **decision set**: 1,691 clips, 3.05 h; hi = Kathbath, 8 reserved speakers (1.00 h);
  en = NPTEL, 4 reserved courses (1.01 h); hi-en = MUCS held-out speakers (1.04 h).
* `v1_val` — selects best.ckpt (comparability with earlier runs): 1,924 clips, 3.40 h
  (en People's Speech 800, hi IndicVoices 584, hi-en MUCS 540).

## 5. Instrumentation

Every 50 updates (train_log): CTC loss, LR, grad norm, s/update, **audio hours processed, language share and
source share of the audio since the last log line**. Every 250 updates (diag_log): layer-wise activation std,
time-variation and cross-clip cosine for all 12 layers, blank-frame %, mean max-prob. Every 50 updates:
layer-group gradient norms (pre-clip), clipping flag, relative weight update, AMP scale/skips. Every 500
updates: per-language CER/WER on both validation sets, macro/micro, distinct %, empty %, one-token %, most
frequent output; all decoded predictions saved in `eval_hyps/`. Per epoch: sampler statistics and the exact
batch order (`batch_order/epochNNN.json`, indices into the training list + its sha256).

**Collapse stop** (calibrated by replaying the logged indicators of earlier runs): from update 2,000, an
evaluation "hits" when ≥ 2 of {distinct < 5 %, blank frames > 97 %, layer-12 time-variation < 0.25} on
`v1_val_clean`; two consecutive hits → save `collapse_uNNNNNN.ckpt`, stop cleanly.

| Run | indicators per eval (distinct / blank / time-var; X = bad) | collapse stop |
|---|---|---|
| E2 (learned) | 500 XXX · 1000 ··· · 1500 ··· · 2000 ··· · 2500 ··· · 3000 ··· | never (worst after 1k: 86 % distinct, 84.7 % blank, 0.55) |
| E3 (collapsed) | 500 XXX · 1000 XXX · 1500 XX· · 2000 XX· · 2500 XX· | at 2,500 |
| Check run (collapsed) | 500–2500 all XXX | at 2,500 |

Every run is "collapsed" at 500 (the normal CTC blank stage), so the stop is inactive before 2,000.

## 6. Decision criteria (at update 3,000 on `v1_val_clean`, then confirmed at the end)

E5 **passes** only if all hold: macro CER < 0.77 (E2's level) and falling between 2,000 and 3,000; each of
hi / en / hi-en < 0.90; ≥ 50 % distinct outputs; blank frames < 95 %; layer-12 time-variation ≥ 0.3 and not
falling; no non-finite gradients and clipping ≤ 20 % of logged updates; decoded predictions contain real words
(manual check of saved hypotheses). Training loss alone is not used.
E5 **fails** if the collapse stop fires or any criterion is missed at 3,000 → no full-data training; next
experiment isolates one cause (source quality, batch composition, duration distribution, CTC feasibility,
gradient/LR) — see `docs/DATA_SOURCE_QUALITY_REPORT.md`.

## 7. Reproducibility and duration

Seed 1234 (model init, CMVN sample, augmentation generator); sampler seed 1234 + epoch. Same GPU (RTX 3050
4 GB, AMP), `.venv310gpu`, torch 2.0.1+cu118. Command:
`.venv310gpu/Scripts/python -u -m src.training.train configs/e5_bucket_shuffle_pool293.yaml`
Expected: ~0.73 s/update + evaluations → update 3,000 after ~40 min; 70-minute cap ≈ 4,000 updates
(~1 pass). Results go to `docs/E5_RESULTS.md`.

## 8. Not decided by E5

If E5 passes we will know the ordering is the cause, but not whether `sortagrad: false` alone (with the old
sampler) would have been enough; the plan treats ordering as one variable. A follow-up split is possible but is
not needed for full-data readiness, because the bucket sampler would be used for full training anyway.
