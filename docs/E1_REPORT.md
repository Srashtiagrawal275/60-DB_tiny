# E1 report — overfit test on 40 V1 clips (version b), 2026-12-07

Run: `experiments/diag/e1_overfit40b_codepoint` (config `configs/e1_overfit40b_codepoint.yaml`), 17:10–17:47,
36.4 min, RTX 3050 4 GB. Data: `v1_e1_overfit40b` (hi 13 = Kathbath 8 + Shrutilipi 5, en 13 = NPTEL,
hi-en 14 = MUCS; 211 s; no IndicVoices / People's Speech after the owner's audio review). Held-out:
`v1_e1_heldout60b` (hi 20 Kathbath, en 20 NPTEL from other speakers/courses, hi-en 20 MUCS v1_val).
Tokenizer: `tokenizers/cp_test4_v1.json` (Test 4's exact 101 ids). Model `h_v1_4x` unchanged, seed 1234,
no augmentation, lr 2.5e-4, warmup 1,500, AMP.

**Result: PASS.** 4,000 optimizer updates = 4,000 passes over the 40 clips (1 update = 2 micro-batches = 1 pass).

| Update | Train macro CER | en / hi / hi-en | Distinct (of 40) | Held-out macro CER | en / hi / hi-en | Distinct (of 60) |
|---|---|---|---|---|---|---|
| 0 | 1.077 | 1.125 / 1.050 / 1.056 | 40 | 1.078 | 1.083 / 1.063 / 1.087 | 60 |
| 500 | 0.028 | 0.000 / 0.000 / 0.084 | 40 | 0.811 | 0.732 / 0.882 / 0.818 | 60 |
| 1,000 | 0.010 | 0.000 / 0.000 / 0.029 | 40 | 0.837 | 0.746 / 0.922 / 0.844 | 60 |
| 1,500 | 0.000 | 0 / 0 / 0 | 40 | 0.807 | 0.735 / 0.875 / 0.812 | 60 |
| 3,000 | 0.000 | 0 / 0 / 0 | 40 | 0.805 | 0.755 / 0.842 / 0.817 | 60 |
| 4,000 | **0.000** (WER 0.000) | 0 / 0 / 0 | **40** | 0.807 | 0.742 / 0.870 / 0.809 | 60 |

Pass criteria (macro ≤ 0.20, each language ≤ 0.35, ≥ 35/40 distinct) met from update ~400. Empty outputs 0 %,
one-token outputs 0 %, at every evaluation. Loss: 2.87 (250) → 0.19 (500) → 0.03 (1,000) → 0.0002 (4,000).
Best checkpoint: update 1,300 (first time macro CER = 0.0).

Held-out CER ~0.8 is expected (40 training clips cannot generalize); the held-out outputs are all different
(60/60) and script-appropriate in part, i.e. no constant-output collapse on unseen audio either.

## Layer diagnostics (all 40 clips): time-variation ratio / cross-clip cosine

| Layer | update 0 | update 500 | update 4,000 | collapsed spm512 @3k (for comparison) |
|---|---|---|---|---|
| 0 (input) | 0.59 / 0.82 | 0.88 / 0.33 | 0.89 / 0.29 | 0.70 / 0.39 |
| 4 | 0.40 / 0.89 | 0.85 / 0.41 | 0.89 / 0.39 | 0.67 / 0.52 |
| 8 | 0.34 / 0.91 | 0.84 / 0.52 | 0.84 / 0.70 | 0.43 / 0.98 |
| 12 (output) | 0.27 / 0.93 | 0.77 / 0.88 | 0.76 / 0.95 | **0.10 / 1.00** |

Upper-layer cross-clip cosine rises in a model that learns too (0.95 at layer 12), so that metric alone does not
identify collapse; the **time-variation ratio** does (0.76 learning vs 0.10 collapsed).

Gradients (400 records, every 10 updates): 34 clipped (all early, during the first updates), 0 AMP-skipped,
0 non-finite. All 14 groups receive gradient. Early updates are dominated by the subsampling and CTC head.

Observation: only 0.25 % of frames are argmax-blank after training; the model memorized by repeating characters
across frames rather than using blanks (allowed by CTC). Watch blank % in E2.

## What E1 does and does not show

Shows: data pipeline, features, CTC loss, greedy decoder, optimizer, and the unchanged 20 M model learn real V1
audio from scratch; no implementation bug blocks learning.
Does not show: why the full-data spm runs collapsed (tokenizer vs data quality vs scale). That is E2 / E3.

Artifacts preserved: `sha256sum -c docs/ARTIFACT_INVENTORY_2026-12-07.sha256` → all 327 files unchanged.
