# E2 report — Test 4 settings on a 9.5 h clean V1 subset, 2026-12-07

Run `experiments/diag/e2_test4_settings_v1clean` (config `configs/e2_test4_settings_v1clean.yaml`),
41.4 min, 3,050 optimizer updates = 24.8 passes over `v1_e2_train_clean` (9.50 h; 123 updates/pass, as Test 4).

**Verdict: in between (no collapse, but no steady improvement after update 1,000).**
Pass criteria at update 2,000 on v1_val_clean: CER ≤ 0.90 ✔ (0.808), ≥ 50 % distinct ✔ (90 %),
layer-12 time-variation ≥ 0.3 ✔ (0.65), "falling" ✘ (0.767 @1k → 0.772 @1.5k → 0.808 @2k).
Fail criteria (> 50 % identical outputs or time-variation < 0.15 at the end): not met (0.18 % identical, 0.66).

| Update | Pass | v1_val macro (en / hi / hi-en) | distinct | v1_val_clean macro (en / hi / hi-en) | distinct |
|---|---|---|---|---|---|
| 0 | 0 | 1.016 | 99 % | 1.026 | 99.9 % |
| 500 | 4 | 1.000 | 1.3 % (32 % empty) | 1.000 | 1.0 % (36 % empty) |
| 1,000 | 8 | **0.797** (0.85 / 0.76 / 0.78) | 86 % | **0.767** (0.74 / 0.78 / 0.78) | 94 % |
| 1,500 | 12 | 0.819 (0.92 / 0.76 / 0.78) | 97 % | 0.772 | 99.5 % |
| 2,000 | 16 | 0.881 (0.91 / 0.82 / 0.91) | 83 % | 0.808 | 90 % |
| 2,500 | 20 | 0.912 (0.98 / 0.90 / 0.86) | 74 % | 0.829 | 91 % |
| 3,000 | 24 | 0.830 (0.89 / 0.80 / 0.80) | 97 % | 0.768 (0.72 / 0.78 / 0.80) | 99.6 % |

Test 4 (pilot data, pilot val): 0.998 @1,000, 0.81 @1,500, 0.766 @2,289. E2 left the blank stage earlier
(between 500 and 1,000) and reached the same level (~0.77), then oscillated 0.77–0.83 instead of improving.
Loss 3.41 (500) → 3.14 (1,000) → 3.03 (1,500) → 3.04 (3,000): flat after ~1,500.

Hypotheses are character babble with the right script, not words (e.g. "इ क क क क", "so e e"): the model has
learned script/language identity and frequent characters, not transcription yet.

Encoder: layer-12 time-variation 0.18 (500) → 0.55 (1,000) → 0.65–0.66 (1,500–3,000); never collapsed
(collapsed V1 spm runs: 0.10). Blank frames 75–85 %. Gradients: 61 records, 2 clipped, 0 skipped, 0 non-finite.

English on v1_val (People's Speech) is 0.89–0.98 vs 0.72–0.75 on clean NPTEL val: the noisy validation audio is
much harder, consistent with the owner's listening judgement.

## Reading

* With Test 4's codepoint tokenizer, clean V1 data does **not** collapse (the 497 h spm2048/spm512 runs did).
* 9.5 h × 25 passes is enough to leave the blank stage but not to transcribe; Test 4 showed the same ceiling.
* Not yet separated: tokenizer (spm vs codepoint) vs data scale/quality. E3 (same run, only spm512) isolates the
  tokenizer.

Artifacts: milestone checkpoints 0/500/1,000/1,500/2,000/3,000, all predictions every 500 updates in `eval_hyps/`,
`diag_log.jsonl`. All 327 earlier files verified unchanged.
