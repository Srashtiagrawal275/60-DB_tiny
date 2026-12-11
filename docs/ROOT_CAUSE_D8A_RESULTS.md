# D8a results: CV Hindi + CV English in training (2026-12-10)

**Verdict, by the pre-registered rules (`docs/D8_PROPOSAL.md`): D8a SUCCESS = FALSE.**
- SHORTCUT_BROKEN_WITHIN_CV = FALSE. Criterion 2 missed by 0.1 point: 10.1 % vs ≤ 10 %.
- Hindi gate vs D4 = PASS.

**Run:**
- `configs/rc_d8a_cvhi.yaml`: 3,075 updates, 36.9 min, no errors.
- Evaluation: `scripts/rc_d8a_eval.py`, u3000 only (owner choice). Evaluation files sha256-identical after.

## u3000, D8a vs D6 vs D4

| Set (unseen speakers / data) | Metric | **D8a** | D6 | D4 | Criterion |
|---|---|---|---|---|---|
| CV **Hindi** test (178 spk) | mostly Latin | **10.1 %** | 91.8 % | 11.6 % | ≤ 10 % → **FAIL (by 0.1)** |
| | reversal penalty | **1.17** | −0.11 | 0.19 | |
| | own>other / CER | 94.4 % / 0.735 | 73.4 % / 0.820 | 70.8 % / 0.777 | |
| CV **English** dev (39 spk) | mostly Latin | 80.8 % | 96.8 % | 20.5 % | ≥ 80 % → **PASS** |
| | reversal / own>other / CER | 0.58 / 78.2 % / 0.794 | 0.55 / 76.0 % / 0.754 | 0.13 / 66.0 % / 0.873 | |
| **Svarah** | mostly Latin | 9.2 % | 20.1 % | 8.5 % | ≥ 80 % → **FAIL** |
| | speech-frame Latin | 6.9 % | 4.3 % | 4.1 % | ≥ 80 % → **FAIL** |
| | reversal / own>other / CER | 0.21 / 73.2 % / 0.890 | 0.14 / 69.0 % / 0.848 | 0.15 / 60.5 % / 0.862 | |
| NPTEL English (`v1_val_clean`) | reversal / CER | **0.03** / 0.724 | 0.05 / 0.720 | 0.01 / 0.707 | |
| **Hindi gate** (Kathbath, 675) | own / rev / CER / Deva | 99.0 % / 0.98 / 0.703 / 95.0 % | 98.4 % / 1.47 / 0.676 / 97.2 % | 86.5 % / 0.78 / 0.712 / 94.9 % | vs D4 → **PASS** |
| Hinglish (MUCS, 540) | own / rev / CER | 89.8 % / 0.42 / **0.840** | 87.5 % / 0.40 / 0.749 | 70.1 % / 0.13 / 0.793 | reported |

## Findings

1. **Within Common Voice the shortcut is broken in substance, but the strict criterion misses by 0.1 point.**
   - CV Hindi written in Latin: D6 91.8 % → D8a 10.1 %. The model now listens to it: reversal −0.11 → 1.17, own>other 73 → 94 %.
   - CV English still mostly written in Latin (80.8 %), with listening kept (0.58).
   - The pre-registered rule says FAIL. That is reported as is; the threshold is not reinterpreted.
2. **Where a source carries only one language, the shortcut remains.**
   - NPTEL English: reversal 0.03, i.e. no listening.
3. **Svarah, an unseen channel, still fails** (9.2 %), as predicted in the proposal. Svarah listening rose slightly (0.14 → 0.21).
4. **Hindi passes the gate vs D4, but is below D6** (reversal 1.47 → 0.98, CER 0.676 → 0.703). Half of the Kathbath training data was replaced, and the gate is measured on Kathbath.
5. **Hinglish CER got worse:** 0.749 (D6) → 0.840. Listening is unchanged (0.42). This needs attention in any next step.
6. **Overall:** the D8a mechanism (the same channel in both languages forces listening) is supported by the data. It only works for channels covered by both languages.

No further experiment has been started.
