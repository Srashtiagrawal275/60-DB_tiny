# Architecture comparison plan — A (Conformer) vs B (GRU) vs C (Zipformer2), pre-registered 2026-12-14

Status: **configs prepared, nothing run.** Each run needs the owner's go-ahead (owner rule: approval before each
training run). Rules below are fixed before any result exists and will not be changed after seeing results.

## 1. Arms
| Arm | Model | Tokenizer | Recipe | Trainer | Config |
|---|---|---|---|---|---|
| A | Conformer `h_v2_4x`, CTC only (the V3 model) | codepoint `cp_test4_v1` | V3: AdamW lr 1e-4, wd 0.01 (no decay on norm/bias), warmup + cosine | existing `src/training/train.py` (unchanged) | `configs/arch_fit_A_conformer.yaml` |
| B | DS-CNN + GRU `base`, CTC (0.91 M) | codepoint | its own recipe: AdamW lr 1e-3 (as run1_small) | existing `train.py` | `configs/arch_fit_B_gru.yaml` |
| C1 | Zipformer2 `zf2_c17` transducer + aux CTC | codepoint | icefall: ScaledAdam 0.045 + Eden, RNN-T 1.0 + CTC 0.3 | `src/training/train_arch.py` | `configs/arch_fit_C1_zf2_cp.yaml` |
| C2 | same as C1 | **BPE 1024** (only difference from C1) | same as C1 | same | `configs/arch_fit_C2_zf2_bpe1024.yaml` |

What each comparison isolates: **A vs C1** = architecture + its native recipe as a package (same data, tokenizer,
batch, updates, augmentation off); **C1 vs C2** = tokenizer only; **B** = small-model reference (not size-matched,
see PARAMETER_BUDGET §5). If A fails and C1 passes, an extra arm **A2** (A with lr raised to 5e-4, everything else
equal) separates "optimizer/LR" from "architecture" — proposed, not scheduled.

## 2. Stage 1 — fit test (brief §6)
- Data: `arch_fit_v1` (`scripts/arch_fit_subset.py`; 664 clips, 60.6 min, 589 speaker groups; 20 min per language,
  each language split across its V3 sources by their V3 hours; clips 2–12 s; sha256 `12d3fb48…b0bea4`). Training
  clips only (from `v3_gate_train`); no evaluation-set audio.
- Train AND evaluate on exactly these clips; **augmentation off** in all arms; 3,000 updates × 72 s batch
  (≈ 60 passes); seed 20261214; AMP; evaluation every 500 updates on the fit set.
- Prior context: the Conformer already memorised 40 clips in E1 (2026-12-07, `docs/E1_REPORT.md`). This test is
  16× larger, to separate "cannot learn" from "cannot fit an hour of varied real speech in a fixed budget".
- **Primary metric:** fit-set CER and WER per language (hi, hi-en, en) of the **final checkpoint (update 3,000)**,
  primary decoder = greedy CTC for A/B, greedy RNN-T for C (CTC of C also reported).
- **PASS:** every language CER ≤ 0.20 **and** WER ≤ 0.40. **PARTIAL:** macro CER ≤ 0.40 (fits slowly).
  **FAIL:** otherwise. Sanity (reported, must hold for PASS): ≥ 90 % distinct outputs, < 2 % empty outputs.
- Held-out sets are evaluated once after the run on the final checkpoint (`v3_eval_vaani`, `v3_eval_nisp`), for
  information only. A fit-set PASS is **memorisation**, never evidence of word recognition.

Estimated time on the RTX 3050: A ≈ 20 min, B ≈ 10 min, C1/C2 ≈ 40 min each (measured 0.64 s per 72 s step +
evaluations) → ≈ 2 h sequentially.

Decision rules after stage 1:
| Outcome | Conclusion | Next |
|---|---|---|
| C passes, A fails | the Conformer + V3 recipe cannot fit 1 h in this budget; C can | (optional A2), then stage 2 with C |
| A and C pass | fitting ability is not the blocker; V3's under-fitting is about budget/regularisation on 43 h | stage 2 with A and C at equal budget |
| C1 passes, C2 fails | subword units hurt at this scale (E3 precedent) | stage 2 with codepoint |
| C2 passes, C1 fails/partial | subword units help | stage 2 with BPE 1024 |
| C fails | stop; investigate C before any longer run (brief: no full training before initial tests pass) | — |

## 3. Stage 2 — short V3 pilot (only for arms that PASS stage 1; separate approval)
- Data: `v3_gate_train` (42.7 h, unchanged); evaluation exactly as the V3 gate: `scripts/v3_gate_eval.py` rules A
  (shortcut) and B (words: WER ≤ 0.90 on Vaani hi/en, NISP hi/en), plus `v1_val`.
- Budget equal to the V3 run: 4,000 updates × 288 s audio per update (72 s × accumulation 4 for C) ≈ 3 h for C.
- Augmentation: owner decision before the pilot (V3 used speed + SpecAugment + channel augmentation; H5 says it may
  slow fitting). One setting for all pilot arms.
- Word-learning claims only from held-out Hindi / Indian English / Hinglish WER and word accuracy (brief rule).

## 4. Recorded for every run
Config, seed, manifest sha256 (train + every eval list), sha256 of the trained (id, text) list, tokenizer sha256,
git commit, versions, parameter count, checkpoints (`best.ckpt`, `last.ckpt`, milestone), hypotheses per eval.
Arms A/B through `train.py` record their usual `run_meta.json`; arm C through `train_arch.py` writes `meta.json`.
