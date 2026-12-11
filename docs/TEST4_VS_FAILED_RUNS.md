# TEST4_VS_FAILED_RUNS.md

Sources: `experiments/hybrid_smoke/stage1_test4_v1_lr2p5e-4.yaml` + `run_meta.json`;
`configs/train_v1_stage1_ctc.yaml` (spm2048 run), `configs/train_v1_stage1_ctc_spm512.yaml` (spm512 run) + their
`run_meta.json`. No git repository exists, so there is no commit; all three runs used the same `src/` code
(no source edits between 2026-12-07 Test 4 and the V1 runs — the only later file is `scripts/diag_logits.py`).

| Setting | Test 4 (learned) | V1 spm2048 (collapsed) | V1 spm512 (collapsed) |
|---|---|---|---|
| Model / preset | hybrid `h_v1_4x` | same | same |
| Encoder params | 18,536,448 | same | same |
| CTC head (V) | 101 → 25,957 | 2048 → 526,336 | 512 → 131,584 |
| **Tokenizer** | **codepoint, 101 ids** | **spm unigram 2048** | **spm unigram 512** |
| **Train data** | **pilot_v2_train: 5,814 clips, 9.48 h** (PS 5.5 h, MUCS 2.8 h, Shrutilipi 1.3 h) | **v1_train: 241,935 clips, 497 h** | **241,934 clips, 497 h** |
| Val data | pilot_v2_val (1,932 clips) | v1_val (1,924 clips) | v1_val |
| Clips dropped (CTC infeasible/empty) | 111 | — | 1 |
| Updates per epoch | 123 | 6,472 | 6,472 |
| Passes over data by update 2,000 | ~16 | 0.31 | 0.31 |
| LR peak / schedule | 2.5e-4, cosine over 200 epochs (24,600 upd) | 2.5e-4, cosine over 77,670 | same as spm2048 |
| Warmup | 1,500 | 3,000 | 1,500 |
| LR at update 3,000 | 2.5e-4 | 2.5e-4 | 2.5e-4 |
| Batch | 144 s × 2 | same | same |
| Max clip | 20 s | same | same |
| SortaGrad (epoch 0 sorted) | yes (123 updates) | yes (6,472 updates) | yes |
| Speed perturb / SpecAugment | 0.9/1.0/1.1; 2×F27, 5×T5 % | same | same |
| Clip / wd / AMP / seed | default 5.0 / 0.01 / fp16 / 1234 | same | same |
| CTC loss | sum / n_tokens, zero_infinity | same | same |
| Decoder | greedy CTC | same | same |
| Eval every | 500 | 3,000 | 3,000 |
| Best result | macro CER 0.766 @2,289 | 0.987 @6,000 | 0.987 @3,000 |

## Meaningful differences

1. **Tokenizer** (codepoint 101 vs spm 512 / 2048).
2. **Data amount and repetition** (9.5 h repeated ~16× vs 497 h seen 0.3× by update 2,000).
3. **Data composition** (pilot sources vs V1 sources: IndicVoices, Kathbath, NPTEL, People's Speech v1,
   Shrutilipi v1, MUCS full).
4. Warmup (only for the spm2048 run) and evaluation interval (no effect on training).

Smallest controlled test that separates (1) from (2)+(3): keep Test 4's exact config and tokenizer, swap the data
for a ~9.5 h V1 subset. If it learns like Test 4, the data content is fine and the cause is the tokenizer or the
scale/repetition; if it collapses, the cause is the data.

Note on "exact Test 4 tokenizer": its 101 ids cover 99.998 % of V1 training characters (unk rate 0.0022 %).
A codepoint vocabulary rebuilt from V1 text would have 157 ids; reusing Test 4's file keeps the comparison exact.
