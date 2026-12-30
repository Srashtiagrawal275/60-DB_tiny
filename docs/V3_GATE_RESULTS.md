# V3 gate results (2026-12-14)

Run: `configs/v3_gate.yaml` (only the training data differs from V2), 4,000 updates, 65.3 min, no collapse
(`experiments/v3/gate_run/`; first attempt crashed before training on a cp1252 print of Devanagari text, kept as
`gate_run_SUPERSEDED_unicode_crash`; rerun with PYTHONIOENCODING=utf-8, no other change). Evaluation:
`scripts/v3_gate_eval.py` (pre-registered), `experiments/v3/gate_eval_v3_u4000.json`, 16 evaluation files sha256-unchanged.

## Verdict
**A. SHORTCUT: FAIL (S1, S5 pass; S2, S3, S4, G1, G2 fail). B. WORDS: FAIL.** Large improvement over V2 on every
shortcut measure except English on sources that are no longer in training (CV English, NPTEL).

| Measure | Rule | V2 u4000 | V3 u4000 |
|---|---|---|---|
| S1 Vaani en, mostly Latin | ≥ 80 % | 1.0 | **81.6 ✅** |
| S2 Vaani hi, mostly Latin | ≤ 10 % | 2.5 | 13.2 ❌ |
| S3 Vaani Hinglish, Latin letters out / ref | ≥ 0.5 × 27.1 = 13.6 | 1.2 | 13.1 ❌ (by 0.5) |
| S4 NISP same voices: en / hi mostly Latin | ≥ 80 / ≤ 10 | 99.5 / 99.4 | **89.5** / 54.8 ❌ |
| S5 own > other (Vaani en/hi, NISP en/hi) | ≥ 75 % | 58–66 | **76.6–85.7 ✅** |
| G1 Svarah mostly Latin | ≥ 60 % | 16.6 | 46.4 ❌ |
| G2 CV Hindi mostly Latin | ≤ 10 % | 86.3 | 17.2 ❌ |
| Reversal penalty Svarah / Vaani en | > 0 = listens | −0.20 / −0.53 | **0.32 / 0.54** |
| Reversed NPTEL English → Latin (G5, ≤ 50) | | 96.8 | **2.6 ✅** |
| MUCS mostly-English → Latin letters (G4, ≥ 50) | | 15.1 | **50.9 ✅** |
| Splice CV-hi + CV-en: Hindi half / English half Latin | | 86.6 / 29.7 | 17.0 / 41.6 |
| CV English dev mostly Latin (G3) | ≥ 80 % | 88.5 | 39.0 ⬇ |
| NPTEL English (v1_val_clean en) mostly Latin | | 97.1 | 5.0 ⬇ |

| Words (B) | Rule | V2 word acc / CER | V3 word acc / CER |
|---|---|---|---|
| Vaani hi | WER ≤ 0.90 | 0.0 % / 0.750 | **3.9 % / 0.673** |
| Vaani Hinglish | reported | 0.0 % / 0.754 | **5.2 % / 0.688** |
| Vaani en | WER ≤ 0.90 | 0.0 % / 0.849 | 0.8 % / 0.752 |
| NISP hi / en | WER ≤ 0.90 | 0 / 0 | 0 / 0 |
| v1_val_clean hi (G7 CER ≤ 0.72) | | 0.759 | 0.727 |

## Reading
1. Balanced shared sources work in the predicted direction: the model listens more (reversal penalty positive,
   own>other up on every set) and the source shortcut shrinks sharply (CV Hindi 86 → 17 %, NISP Hindi 99 → 55 %,
   reversed NPTEL 97 → 3 %, Svarah 17 → 46 %).
2. English generalisation is the weak side: V3 English = Vaani (North-East heavy) + NISP read + MUCS lectures.
   Sources not in training (CV English, NPTEL) are now mostly written in Devanagari.
3. Words appear for the first time (Vaani Hindi 3.9 %, Hinglish 5.2 %) but far from 10 %; this is a 4,000-update
   (~6 pass) run, so data alone was not expected to pass B.
