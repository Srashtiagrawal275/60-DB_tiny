# Project status report — 2026-12-07 (Monday)

Where the project stood at the end of Friday 2026-12-04, and what was restarted today.
Sources: run logs in `experiments/`, configs, and the project notes. Nothing below is estimated
unless marked "planned" or "estimate".

---

## 1. Goal (unchanged)

* From-scratch **streaming** speech-to-text. Long-term target: 22 Indian languages.
  First version (V1): **Hindi, English, Hinglish**.
* Size on the phone: **about 20 MB** (INT8, so about 20 M parameters). Accuracy comes first.
* The DS-CNN+GRU baseline (`configs/model.yaml`, ~1.9 MB) is the fixed reference. It is never edited.

## 2. Timeline so far

| Date | Phase | Result |
|---|---|---|
| Nov 30 – Dec 1 | Phase 1 audit | Spec checked, datasets and teacher APIs probed (`docs/phase1_audit.md`) |
| Dec 1 – 3 | Phase 2 data | Slow network (~35 KB/s), so a **reduced pilot**: ~9.5 h train, 3.3 h val, frozen v2 test split (`configs/data.yaml`, `docs/data_audit.md`) |
| Dec 2 | Phase 3 | Overfit test and trial run passed (`experiments/phase3_*`) |
| Dec 3 | Phase 4 baseline | DS-CNN+GRU, 1.9 MB, CPU, 22k updates: **macro val CER 0.635** (en 0.71 / hi 0.60 / hi-en 0.59) |
| Dec 3 | Phase 4 Conformer c_s | 7.4 M params, GPU: best **macro CER 0.783 @ update 3000**, then got worse (0.87 @ 7000). lr 1e-3 collapsed. |
| Dec 4 | New plan | Owner's CPU plan doc → measured; GPU (RTX 3050) is ~11x faster, so training uses the GPU. Chose the **545 h V1 data plan** and the **hybrid RNN-T + CTC** model. |
| Dec 4 | V1 code | `src/models/hybrid_rnnt_ctc.py`, preset `h_v1` (21.4 M params ≈ 21 MB INT8), SentencePiece tokenizer, 2-stage CTC→hybrid training in `train.py`, tests in `tests/test_hybrid.py` |
| Dec 4 afternoon | Smoke tests | The 20 M hybrid **does not learn on the 9.5 h pilot**: output collapses to blanks. Diagnosis started (section 3). |
| Dec 4 evening → Dec 5 04:41 | Test-set download | Svarah and Lahaja download **failed all night** (timeouts, DNS errors). Bad 2.4 GHz USB Wi-Fi dongle. **No V1 data was downloaded.** |

## 3. Friday's last thread: why does the V1 model collapse?

All runs use the same pilot data and validation set. CER 1.0 means the output is empty (blank-only).

| Run (experiments/hybrid_smoke/) | Model | Tokens | Change tested | Best macro CER | End state |
|---|---|---|---|---|---|
| stage1_ctc | h_v1 8x, 20.2 M | spm-512 | first try, warmup 300 | 1.0 | collapsed by ~150 updates |
| stage1_ctc_v2 | h_v1 8x | spm-512 | warmup 1500, SortaGrad, batch 288 s | 0.993 | collapsed ~2400 |
| stage2_hybrid | h_v1 + RNN-T | spm-512 | started from stage1_ctc (already collapsed) | 1.0 | not informative |
| stage1_ctc_4x | h_v1_4x | spm-512 | 4x subsampling (more frames per token) | 0.994 | collapsed |
| regress_conformer_c_s | Conformer c_s 7.4 M | codepoint | old working recipe in the **current** train.py | 0.777 @3000 | matches the Dec 3 run (0.783) → **train.py not broken** |
| stage1_ctc_4x_codepoint (Test 1) | h_v1_4x 19.6 M | codepoint | tokenizer only | 0.910 @2000 | collapsed at ~2500 → **tokenizer is not the cause** |
| stage2_test_cs_equiv (Test 2) | c_s-sized encoder in the hybrid class, 8.4 M | codepoint | hybrid code path | **0.752 @3000**, still improving | **cut off at 23.8 min** (session ended). **Hybrid code is fine.** |

**What Friday showed:**

1. The training code, the hybrid model class, and the tokenizer all work.
2. What is left: the **12 × 256 (20 M) encoder** collapses on 9.5 h of data at peak LR 5e-4.
   Test 1 also differed from Test 2 in batch size (192 s vs 288 s) and clip cap (12 s vs 20 s).
   That confound was still open.
3. Even the "working" models are weak on this data. The c_s Conformer never got below CER 0.78 and
   then drifted back up, while the tiny baseline reached 0.635 after ~100 epochs.
   The LR stays at its peak (cosine over 200 epochs), which probably drives the late drift.
   **9.5 h is far too little for a 20 M-parameter Conformer.** The planned 545 h is the real fix.

## 4. What changed over the weekend

* **The network is fixed.** The laptop now uses the built-in MediaTek Wi-Fi 6 card on 5 GHz
  (channel 157, 79 % signal) instead of the Realtek 2.4 GHz USB dongle.
  Measured today: ~9.7 MB/s on a speed test, and Svarah's 1.1 GB downloaded in under a minute
  (on Friday it failed all night). The 545 h plan is now practical: ~40–60 GB (estimate) is about
  1–2 hours of downloading.
* Disk: D: has 137 GB free; C: has 50 GB free.

## 5. Restarted today (2026-12-07)

1. **Test 3**: `experiments/hybrid_smoke/stage1_test3_v1size_cs_settings` —
   the full-size h_v1_4x (19.6 M) with exactly Test 2's settings (effective batch 288 s = 2 × 144,
   clips ≤ 20 s, codepoint, lr 5e-4).
   *Collapses* → the cause is model size/depth at this LR on 9.5 h. *Learns* → it was the batch/clip settings.
   Result: see section 7.
2. **V1 test-set download**: Svarah (done, 3 files, 1.1 GB) and Lahaja (in progress, 4 files, 1.42 GB),
   via `scripts/phase2_download.py`. Log: `experiments/phase2_logs/download_v1_testsets_2026-12-07.log`.

## 6. Next steps (planned)

1. Finish the collapse diagnosis (Test 3, then a lower peak LR or LR decay if needed). Keep this short:
   the pilot data cannot show what the 20 M model can do.
2. **Download V1 training data (545 h plan)**: IndicVoices-hi, Kathbath-hi, Shrutilipi (capped at 30–40 h),
   NPTEL en, People's Speech, MUCS. Plus MUSAN for noise.
   Add the file counts to `configs/data.yaml` using the measured hours/GB
   (IndicVoices ≈ 18 h/GB, Kathbath ≈ 8.5 h/GB; NPTEL still to be measured).
3. Pack the data, build the spm-2048 tokenizer from training text only, then run stage 1 (CTC) and
   stage 2 (hybrid) on the full data. Planning figure: ~0.55 h per 545 h pass for CTC and ~2 h for hybrid
   on the RTX 3050.
4. Evaluate on Lahaja, Kathbath-test, Svarah and MUCS-test, and compare against the baseline.

## 7. Test 3 result (finished 2026-12-07)

| Update | 500 | 1000 | 1500 | 2000 | 2386 (end, 30 min) |
|---|---|---|---|---|---|
| macro CER | 1.0 | 0.994 | **0.778** | 1.0 | 1.0 |
| LR | 1.7e-4 | 3.3e-4 | 5.0e-4 (peak) | 5.0e-4 | 5.0e-4 |

The 20 M model **learns faster** than the c_s-sized model (0.778 at update 1500; Test 2 was still at
~0.99 there). It then **collapses to blank output right after the LR reaches its 5e-4 peak**. Batch size
and clip cap are ruled out. **Cause: the peak LR is too high for the 12 × 256 encoder.**

**Test 4** (running): `stage1_test4_v1_lr2p5e-4`, the same run with peak LR 2.5e-4.

## 8. V1 data pipeline (started 2026-12-07)

Downloads (all at `D:/STT-60db-data/raw/`, recorded in `_download_record.json` per source):

| Source | Role | Files | Notes |
|---|---|---|---|
| IndicVoices hi | train + val | 15 train + 1 valid | ~160 h (estimate) |
| Kathbath hi | train + **test** | 15 train + 2 valid | HF has no Kathbath test; its official valid is used as the test set |
| Shrutilipi hi (v1) | train | 5 shards | ~35 h; pilot held-out shards 00112/00029 excluded |
| NPTEL en | train | 2 files | 156 h raw per file; ~77 h per file at alignment ≥ 0.85 and 1–20 s |
| People's Speech en (v1) | train | 14 train shards | ~100 h |
| MUCS hi-en (v1) | train | all 23 | ~85–90 h |
| Svarah en / Lahaja hi | test | 3 / 4 | done |
| MUSAN | noise augmentation | 1 archive, 11.1 GB | OpenSLR server-limited at ~1 MB/s, ~3 h |

All audio decodes with the existing loader (FLAC/WAV, NPTEL MP3; all 16 kHz).

Pipeline: `scripts/phase2_build_manifest.py` (extended with a speaker/course group and NPTEL alignment)
→ `scripts/v1_make_splits.py` (new; writes `data/splits_v1/`; the pilot split is untouched)
→ `scripts/phase3_pack_audio.py` per split.
Leakage control: speakers/shows/courses found in any val/test set are removed from train, as are
identical audio and identical transcripts (≥ 25 characters).
Known caveat: the pilot Hindi test (Shrutilipi radio news) shares newsreaders with the Shrutilipi
training shards, so pilot-test Hindi scores will be optimistic. The V1 Hindi tests (Lahaja, Kathbath) are clean.

**Decision (2026-12-07, owner):** the first full V1 training run uses **no MUSAN noise augmentation**,
only speed perturbation and SpecAugment. MUSAN stays downloaded; it is added later only if an evaluation
on noisy audio shows a need.
