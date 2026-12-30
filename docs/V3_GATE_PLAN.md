# V3 gate: balanced shared-source data (prepared 2026-12-14) — RUN NOT APPROVED YET

## What changes vs the V2 gate
Only the training data. `configs/v3_gate.yaml` = `configs/v2_gate.yaml` except `train: v3_gate_train`,
`out_dir: experiments/v3/gate_run`, and two extra evaluation sets (`v3_eval_vaani`, `v3_eval_nisp`). Model
(h_v2_4x), features, optimizer, LR schedule (4,000 updates), sampler, augmentation, seed: identical.

## Data (packed 2026-12-14, `scripts/v3_pack.py`, log `experiments/v3/pack_log.json`)
| Set | Clips | Hours | Content |
|---|---|---|---|
| `v3_gate_train` (index list, D:) | 27,533 | 42.69 | hi 15.18 / hinglish 12.67 / en 14.84 |
| └ Vaani (owner-reviewed 59/60) | | 29.94 | hi 10.00 / hinglish 10.00 / en 9.94 |
| └ NISP same 53 speakers | | 4.74 | hi 2.51 / en 2.23 |
| └ MUCS balanced | | 8.02 | hi 2.67 / hinglish 2.67 / en 2.67 |
| `v3_eval_vaani` (Vaani TEST split) | 2,232 | 3.00 | 1.0 h per language, 0 speakers in training |
| `v3_eval_nisp` (32 NISP test speakers) | 1,256 | 3.07 | hi 1.53 / en 1.54, same people in both |

New audio sets on C: `v3_vaani_train`, `v3_vaani_eval`, `v3_nisp_hi_train`, `v3_nisp_hi_eval` — every clip verified
bit-identical to its raw WAV, then the raw Vaani duplicates (3.80 GB) were deleted (owner option A). Leakage rule:
240 training clips whose transcript is in an evaluation set were removed (`experiments/v3/leakage_removed.jsonl`;
mostly NISP English prompt sentences shared by all NISP speakers). Loader check: 0 bad clips, 0 unknown tokens.

## Decision rules (pre-registered in `scripts/v3_gate_eval.py` before training)
A. SHORTCUT PASS = S1–S5 + G1 + G2: Vaani en ≥ 80 % Latin, Vaani hi ≤ 10 % Latin, Vaani Hinglish Latin share ≥ half of
the reference's, NISP same voices (en ≥ 80 % / hi ≤ 10 % Latin), listening ≥ 75 % own>other on Vaani/NISP hi+en,
Svarah ≥ 60 % Latin, CV Hindi ≤ 10 % Latin.
B. WORDS PASS = WER ≤ 0.90 on Vaani hi, Vaani en, NISP hi, NISP en.
Reported for comparison: V2 G1–G8, CER/WER everywhere, V2 gate u4000 on the same sets.

## Run (needs owner go-ahead)
`.venv310gpu/Scripts/python -u -m src.training.train configs/v3_gate.yaml` (~66 min on the RTX 3050, as V2), then
`.venv310gpu/Scripts/python scripts/v3_gate_eval.py --ckpt V3=experiments/v3/gate_run/ckpt_u004000.ckpt
--ckpt V2=experiments/v2/gate_run/ckpt_u004000.ckpt --out v3_u4000` (~35 min).
Expected (my estimate, not a rule): A likely improves; B (words) unlikely to pass from data alone.
