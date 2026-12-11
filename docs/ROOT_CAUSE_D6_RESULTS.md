# D6 results: Common Voice India-accent as a second English source (2026-12-10)

**Verdict, by the locked definition (`experiments/rootcause/d6_provenance/D6_SUCCESS_DEFINITION.md`): D6 = FAIL.**
- English on Svarah: **FAIL**.
- Hindi retained: **PASS**.

**Run:**
- `configs/rc_d6_cv_english.yaml`: 3,075 updates, 40.1 min.
- A first launch crashed at the u0 eval print because of console encoding, before any training step. It is kept as `d6_cv_english_failed_start_encoding`.

**Evaluation:**
- `scripts/rc_d6_svarah_eval.py` v2 (sha256 43b61036…).
- All Svarah / Common Voice / validation files verified sha256-identical after evaluation.
- The run paused overnight, probably because the laptop went to sleep; the results are unaffected.
- Outputs: `experiments/rootcause/d6_eval_trajectory.json` and `d6_svarah_eval_u{1000,2000,3000}.json`.

## Decision metrics at u3000 (D6 vs D4)

| Required | Threshold | D6 | D4 | Result |
|---|---|---|---|---|
| Svarah: Latin share, speech frames | ≥ 80 % | 4.3 % | 4.1 % | FAIL |
| Svarah: hypotheses mostly Latin | ≥ 80 % | 20.1 % | 8.5 % | FAIL |
| Hindi: own > other | ≥ 75 % and ≥ D4 − 5 | **98.4 %** | 86.5 % | PASS |
| Hindi: reversal penalty | ≥ 0.5 and ≥ D4 − 0.1 | **1.47** | 0.78 | PASS |
| Hindi: CER | ≤ D4 + 0.02 | **0.676** | 0.712 | PASS |
| Hindi: Devanagari share, speech | ≥ 90 % | 97.2 % | 94.9 % | PASS |

## Reported (not part of the decision)

| u3000 | D6 | D4 |
|---|---|---|
| Svarah CER / char accuracy | 0.848 / 15.2 % | 0.862 / 13.8 % |
| Svarah own > other / reversal | 69.0 % / 0.14 | 60.5 % / 0.15 |
| Common Voice monitoring (unseen speakers): mostly Latin | **96.8 %** | 20.5 % |
| Common Voice monitoring: CER / own > other / reversal | 0.754 / 76.0 % / 0.55 | 0.873 / 66.0 % / 0.13 |
| NPTEL en CER (not worse than D4 + 0.02) | 0.720 | 0.707 (PASS) |
| Hinglish own > other / reversal / CER | 87.5 % / 0.40 / 0.749 | 70.1 % / 0.13 / 0.793 |

**Hindi trajectory** (own > other, reversal, CER):

| | u1000 | u2000 | u3000 |
|---|---|---|---|
| D6 | 55.6 % / 0.85 / 0.993 | 69.8 % / 2.45 / 0.718 | 98.4 % / 1.47 / 0.676 |
| D4 | 56.3 % / 0.18 / 1.000 | 63.7 % / 0.50 / 0.749 | 86.5 % / 0.78 / 0.712 |

- **HINDI_PRESERVED_THROUGHOUT = false**, under the pre-registered rule: reversal fell 2.45 → 1.47 between u2000 and u3000, which exceeds the −0.1 limit.
- D6 nevertheless stayed better than D4 on every Hindi measure at every update.

**Svarah mostly-Latin over training:**
- D6: u1000 0 %, u2000 **54.6 %**, u3000 20.1 %.
- D4: 1.0 %, 0.6 %, 8.5 %.

## Interpretation (facts first, then the most likely reading)

1. **Hindi is not harmed. It improves clearly.** Adding Common Voice and halving NPTEL improved every Hindi and Hinglish listening measure and the CERs relative to D4.
2. **English generalises to new *Common Voice* speakers, but not to Svarah.**
   - On unseen Common Voice speakers, D6 writes English on 96.8 % of clips (D4: 20.5 %) and listens better (reversal 0.55 vs 0.13).
   - On Svarah, a different recording setup with the same Indian accent, it does so on only 20.1 %.
   - The most likely reading: the model learned **two** English channels, NPTEL and Common Voice, rather than English from the speech itself. The source shortcut was widened, not removed.
3. **The Svarah gain was not stable.** Svarah mostly-Latin peaked at 54.6 % at u2000 and fell to 20.1 % at u3000, while the training CERs kept improving. The model moved toward the training channels late in training.
4. **The speech-frame Latin-share probe is low on every non-NPTEL set,** including Common Voice dev, where 96.8 % of outputs are English but the probe reads 18.3 %. This probe scores the model on a subset of frames taken out of context, and it seems to track the NPTEL channel more than the language. The hypothesis-level measure is the more direct one. This does not change the verdict, which fails on both measures.

## What this does NOT show
- It does not show that the model "can't learn English". On Common Voice speakers it can.
- It says nothing about production accuracy. CERs are still 0.68–0.85.
- It does not test longer training. Both runs stop at about 3,000 updates.

No further experiment has been started.
