# Full-data check run — E2 recipe on the 293 h clean pool, 2026-12-08

Run `experiments/diag/full_check_codepoint_pool293` (config `configs/full_check_codepoint_pool293.yaml`), 11:30–12:08,
stopped by the agreed rule at update 3,000 (of ~3,790 in the first pass). Training set `v1_clean_pool`
(index-only, 154,120 clips after the 20 s cap, 293.2 h: hi 73.7 / en 132.1 / hi-en 87.7). Codepoint tokenizer
(Test 4 artifact, 101 ids), all other settings as E2; LR curve shaped for 40 passes (peak 2.5e-4 reached at 1,500).

**Verdict: FAIL (collapse).** Agreed rule at update 3,000: v1_val_clean CER must be < 0.77 and falling, ≥ 50 %
distinct, layer-12 time-variation ≥ 0.3. Result: 0.997, 0.06 % distinct, 0.13.

| Update | v1_val_clean CER | distinct | most frequent output | layer-12 time-var | blank frames |
|---|---|---|---|---|---|
| 0 | 1.027 | 100 % | random | 0.27 | 0 % |
| 500 | 1.000 | 0.06 % | empty | 0.08 | 100 % |
| 1,000 | 0.997 | 0.12 % | "अ" | 0.24 | 99.3 % |
| 1,500 | 0.990 | 0.4 % | empty | 0.15 | 99.2 % |
| 2,000 | 0.982 | 0.18 % | "इस" | 0.21 | 98.6 % |
| 2,500 | 0.982 | 0.3 % | "so" | 0.21 | 98.2 % |
| 3,000 | 0.997 | 0.06 % | "अ" | 0.13 | 99.3 % |

E2 at the same updates: 0.767 @1,000, encoder 0.55–0.66. Unlike E3 (whose encoder recovered to 0.62), here the
encoder itself stays collapsed (0.08–0.24). Gradients: 60 records, 10 clipped (E2: 2), norm spikes up to 11.

## Main finding: every collapsed large run was still inside the SortaGrad pass

`sortagrad: true` makes the whole FIRST PASS run shortest→longest, unshuffled (src/training/train.py:310).

| Run | updates per pass | stopped at | inside sorted pass? | result |
|---|---|---|---|---|
| Test 4 (9.5 h pilot) | ~123 | 2,289 | only first 123 | learned |
| E2 (9.5 h clean) | 123 | 3,075 | only first 123 | learned (0.77) |
| E3 (9.5 h, spm512) | 123 | 3,075 | only first 123 | collapsed |
| V1 spm2048 (497 h) | ~6,200 | 6,000 | **entire run** | collapsed |
| V1 spm512 (497 h) | ~6,200 | 4,200 | **entire run** | collapsed |
| this check (293 h, codepoint) | ~3,790 | 3,000 | **entire run** | collapsed |

Sorting by length also blocks the data by source (clip length differs per dataset). Language share of the 150
updates before each evaluation (from the actual batch order):

| Updates | en | hi | hi-en |
|---|---|---|---|
| 850–1,000 | 0 % | 1 % | **99 %** |
| 1,100–1,250 | 42 % | 58 % | 1 % |
| 1,850–2,000 | 57 % | 42 % | 0 % |
| 2,850–3,000 | 63 % | 14 % | 23 % |

So the model sees long stretches of one language and similar-length clips, a non-stationary stream unlike the
shuffled stream E2 trained on after update 123. The favourite output changes between evaluations ("अ", "इस",
"so"), consistent with chasing the current stretch, although it does not match the current language every time.

## Reading

* The codepoint tokenizer alone does **not** make full-data training work. E3's result stands for the 9.5 h
  setting (spm512 collapses where codepoint learns), but the 497 h failures share a second suspect: the long
  sorted first pass. This confound was not visible before because no large run ever left its first pass.
* Hypothesis (not yet tested): SortaGrad over a pass of thousands of updates causes or locks in the collapse.
* Proposed next test (needs approval), one change: this check run with `sortagrad: false` (shuffled length
  buckets from update 0, as E2 had from update 123 on). Same stop rule at update 3,000 (~40 min).

Artifacts: milestone checkpoints 0/1,000/2,000/3,000, best/last.ckpt, eval_hyps/, diag_log.jsonl, train_log.jsonl.
