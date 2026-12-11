# D1 results: synthetic alphabet test (run 2026-12-08, report 2026-12-09)

**Verdict: PASS.** Held-out test CER was **0.0152 at update 500** and **0.0014 at update 2,000**; the threshold was ≤ 0.10 by update 2,000.

The frequency-swap probe shows that the model reads the **tone frequencies**, not silence, duration or loudness.

## 1. Configuration and code version

- **Config:** `configs/rc_d1_synthetic.yaml`.
  - It equals `configs/e2_test4_settings_v1clean.yaml` except for the data (train / val / diagnostic set) and run control: out_dir, eval every 250 updates, milestones 0/500/1000/1500/2000, stop_after_updates 2000, max_minutes 45, no extra eval sets.
  - Owner-approved Fix 1: a separate validation set. Fix 2: a 45-minute cap.
- **Unchanged from E2:**
  - model h_v1_4x (19,633,866 params) and tokenizer `cp_test4_v1` (101 ids);
  - CTC only (rnnt 0); AdamW lr 2.5e-4, wd 0.01; warmup 1,500; `schedule_epochs` 200;
  - batch 144 s × 2 accumulation; clip 5.0; AMP fp16;
  - speed perturbation 0.9/1.0/1.1; SpecAugment (2 × 27 frequency bins, 5 × 5 % time); sortagrad; seed 1234.
- **LR schedule (documented, not compensated):**
  - On the 2 h synthetic set the schedule has 5,200 total updates (52 batches per pass), against E2's 24,700.
  - The LR at update 2,000 was **2.39e-4 = 95.6 % of peak**; E2 at update 2,000 was 99.9 %.
- **Code and data checksums:** `experiments/rootcause/d1_provenance/sha256_pre_run.txt` (train.py, model files, features, packed, tokenizer, generator, config, all 9 synthetic data files). After the run, `sha256sum -c` shows every file unchanged.
- **Commands run:**
  ```
  .venv310gpu/Scripts/python.exe scripts/rc_d1_make_synth.py
  .venv310gpu/Scripts/python.exe -u -m src.training.train configs/rc_d1_synthetic.yaml
  .venv310gpu/Scripts/python.exe scripts/rc_d1_analyze.py        # read-only, after training
  ```
- **Runtime:** 16.4 min for 2,000 updates (about 0.44 s per update). Stopped by `stop_after_updates`; the 45-minute cap was not reached.

## 2. Synthetic data (`scripts/rc_d1_make_synth.py`)

- **Alphabet:** 20 symbols, the letters a–t (existing token ids). Symbol k is a two-tone chord, with f1 ∈ {300, 450, 600, 800, 1000} Hz and f2 ∈ {1200, 1600, 2000, 2600} Hz. Symbols differ **only** in spectral shape.
- **Every tone has the same RMS level**, so energy carries no identity information.
- **Variation added:**
  - duration 60–160 ms per tone, with 10 ms ramps;
  - ±3 % frequency jitter per token;
  - gaps of 0–80 ms between tones (≥ 40 ms before a repeated symbol);
  - white noise at 25 dB SNR;
  - overall gain ±6 dB.
- **Sequences:** 4–25 symbols long, no spaces.

| Set | Seed | Sequences | Hours | Unique sequences | Symbol count min / max | Used by |
|---|---|---|---|---|---|---|
| rc_d1_synth_train | 1 | 3,000 | 1.998 | 3,000 | 2,131 / 2,242 | training |
| rc_d1_synth_val | 3 | 300 | 0.208 | 300 | 202 / 255 | validation, best checkpoint, early stopping, training-time diagnostics |
| rc_d1_synth_test | 2 | 300 | 0.196 | 300 | 187 / 245 | **only** `scripts/rc_d1_analyze.py`, after training |

## 3. Train / validation / test separation

These checks passed **before** any data was written:
- **Overlapping sequences:** 0 between train and val, 0 between train and test, 0 between val and test.
- **Datasets loaded by training:** `train.py` loads only `cfg[train]`, `cfg[val]`, `cfg[diag_set]` and `cfg[extra_eval_sets]` (`train.py:134, 136, 260, 262`). The config sets train = rc_d1_synth_train, val = diag = rc_d1_synth_val, and has no extra sets.
- **Checkpoint selection and early stopping** use only the `val` evaluation (`train.py:511-525`). The collapse stop and word gate are not configured.
- **No test-data path** appears anywhere in the config. The only "test" string is the tokenizer file name `cp_test4_v1`.
- The analysis script writes only to `experiments/rootcause/d1_analysis.json` and does not touch the run.
- **Isolation:** all outputs are in `experiments/rootcause/d1_synthetic/` and `D:/STT-60db-data/packed/rc_d1_synth_*`. These paths did not exist before the run, and no E1–E6 file was written.

## 4. Learning curves

| Update | LR | Train loss (augmented) | Val CER | Test CER | Train-sample CER | Blank frames (test) |
|---|---|---|---|---|---|---|
| 0 | – | – | 2.441 | 2.500 | 2.505 | 0.0 % |
| 250 | 4.2e-5 | 3.31 | 1.000 (all blank) | – | – | – |
| 500 | 8.3e-5 | 1.31 | 0.0121 | **0.0152** | 0.0165 | 67.0 % |
| 750 | 1.25e-4 | 1.02 | 0.0031 | – | – | – |
| 1,000 | 1.67e-4 | 0.93 | 0.0022 | **0.0016** | 0.0022 | 74.1 % |
| 1,250 | 2.08e-4 | 0.80 | 0.0026 | – | – | – |
| 1,500 | 2.50e-4 | 0.87 | 0.0020 | **0.0016** | 0.0016 | 74.9 % |
| 1,750 | 2.47e-4 | 0.85 | 0.0015 | – | – | – |
| 2,000 | 2.39e-4 | 0.82 | 0.0013 | **0.0014** | 0.0013 | 75.0 % |

The training loss stays around 0.8 even though CER is near 0. That is because the loss is measured on augmented audio: SpecAugment frequency masks can wipe out a tone, and time masks can delete symbols. Test CER equals training CER, so the model generalises rather than memorising.

## 5. Per-symbol accuracy, confusions and predicted symbols (test set)

| Checkpoint | Per-symbol accuracy (min–max) | Remaining errors | Predicted symbols |
|---|---|---|---|
| u0 | 0–33 % | – | 85 % non-alphabet tokens (ओ 22 %, व 18 %, इ 12 %…) |
| u500 | 96.1–100 % | Mostly deletions (q: 8). 1 k→j, 1 p→o; insertions are doubled letters | Only a–t, each 4.6–5.7 % (true distribution about 5 % each) |
| u2000 | 98.6–100 % | h→d ×3 (h = 450 + 2000 Hz, d = 300 + 2600 Hz), 3 single deletions, 0 insertions | Only a–t, matching the true distribution |

Representative test predictions (u2000; all exact):
- `fcfiqjbgmqotdrblfenglf`
- `gpbjnddjqdjlhk`
- `sjremlegmbhkllpsat`
- `tpqo`

At u500, two typical errors were `fcfiqjbgmqotdrblfenglf` → `…gmotdr…` (one `q` deleted) and `tpqo` → `tppqo` (one inserted `p`).

## 6. Shortcut probes (100 new sequences, seed 4; same texts in three versions)

| Checkpoint | Control CER | Swap: CER vs original text | Swap: CER vs π(text) | Uniform-timing CER |
|---|---|---|---|---|
| u0 | 2.51 | 2.48 | 2.48 | 2.45 |
| u500 | 0.016 | 0.954 | **0.021** | 0.001 |
| u1000 | 0.001 | 0.964 | **0.0015** | 0.001 |
| u2000 | 0.000 | 0.965 | **0.0015** | 0.000 |

- **Swap:** every letter c was played with the frequencies of letter π(c), using a fixed derangement (π = a→l, b→j, c→k, …). The model then writes π(c). It follows the **frequencies**, not timing or position.
- **Uniform:** every tone is 110 ms, every gap 40 ms, with no gain change. Accuracy is unchanged, so duration, gap and loudness cues are not being used.

## 7. Layer-wise representations (24 fixed test clips; same metric code as Stage 1)

| Checkpoint | conv1 rank | conv2 rank | enc_input rank | enc_input retrieval | block01 retrieval | block12 retrieval | conv2 / block01 rel_change (20 dB noise) |
|---|---|---|---|---|---|---|---|
| u0 | 7.09 | 15.01 | 18.42 | 16.1 % | 25.5 % | 29.4 % | 0.89 / 0.55 |
| u500 | 12.93 | 11.37 | 12.65 | 55.8 % | **98.5 %** | 98.8 % | 0.51 / 0.41 |
| u1000 | 10.76 | 9.23 | 10.98 | 46.3 % | 98.2 % | 94.7 % | 0.42 / 0.37 |
| u2000 | 9.27 | 8.39 | 9.67 | 35.7 % | 90.0 % | 94.7 % | 0.37 / 0.37 |

Time variation at block01 rose from 0.72 to 0.93. At CTC logits it rose from 0.55 to 0.99 (sharp, frame-specific outputs).

**Comparison with real-speech training (Stage 1, E2/E5/E6).** Absolute values are not comparable across different signals; the direction of change is.

| Signal | Front-end rank | Block 1 frame retrieval | Reaction to 20 dB noise |
|---|---|---|---|
| Synthetic (D1) | Stays at ≈ 10 | **Rises** from 25 % to 90–98 % | **Falls**: the model becomes robust to noise |
| Real speech (Stage 1) | Shrinks from ≈ 7.5 to 2–3 | **Falls** from 14 % to < 2 % | **Rises** from 0.98 to 1.3–1.5 |

Same code, same recipe, opposite outcome.

## 8. Gradients and parameter updates

- **Logged records** (every 50 updates, 40 total):
  - **Clipping:** 1 clipped record, at update 50 (pre-clip norm 22.6, during the first steps).
  - **Non-finite gradients and AMP skips:** 0.
  - **AMP scale:** stable at 16,384.
  - **Subsampling gradient:** about 1.1–2.8 after warmup; no spikes.
- **Fixed training batch** (fp32, no optimizer step):
  - Total gradient: 44.1 at u0, 1.15 at u500, 0.64 at u2000.
  - No non-finite gradients at any checkpoint.
- **Adam update ÷ weight at u2000:** conv2 2.3e-3, conv1 1.5e-3, inp 1.3e-3, block01 1.2e-3, block06 1.1e-3, block12 6.9e-4, CTC head 3.4e-4.
  - As in real-speech training, **the front-end gets the largest relative updates**, and they grow as the LR warms up (conv2 1.1e-3 at u500 → 2.3e-3 at u2000).
  - Here this caused no instability within 2,000 updates.

## 9. What D1 establishes

1. The unchanged pipeline can learn a **generalising** acoustic-to-symbol mapping from spectral content alone, quickly: test CER 0.015 by update 500. The pipeline covers the model, causal front-end, chunked attention, codepoint tokenizer, CTC loss, AdamW, LR warmup, AMP, augmentation and the training loop.
2. It learns from the **frequencies**, as the swap and uniform-timing probes show, and not from silence, duration or amplitude shortcuts.
3. The front-end and Block 1 **can** preserve and sharpen frame-level acoustic detail under this exact recipe.
4. Together with Stage 1 (all maths checks passed), this makes a **generic code defect very unlikely** as the cause of the real-speech failure. The 0.77 plateau is specific to **real speech under this recipe and data**.

## 10. What remains unknown

D1 is a deliberately easy task. It does **not** test:
- speaker and channel variability;
- sounds that change with their neighbours (co-articulation);
- a ~100-symbol set with very uneven frequencies;
- spelling that is not one letter per sound (English orthography, Hindi matras and conjuncts);
- the source↔language confound.

Questions still open:
- Why the front-end shrinks to 2–3 dimensions on real speech. Candidates:
  - **S1:** learning rate or optimization, i.e. the shortcut is reached early and never left. → D4.
  - **S2:** the channel/language confound.
  - the difficulty of the real mapping for this model size and context.
- Whether memorising real speech still works when augmentation is on. → D5.

The front-end also receives the largest relative updates in D1. That is consistent with Stage 1, but on this easy task it is harmless. Whether it matters on real speech, over longer runs, is untested.

## 11. Recommendation (not started; awaiting approval)

**D4, the lower-LR comparison on E2's 9.5 h clean set.**
- **Single variable:** lr 2.5e-4 → 1.0e-4.
- **Measurements:** the same Stage-1 representation and gradient diagnostics at updates 0 / 1,000 / 2,000 / 3,000.
- **PASS:** encoder-input rank ≥ 5, Block 1 retrieval ≥ 5 %, prefers its own transcript on ≥ 75 % of clips, and clean CER < 0.767.
- **Time:** about 40 min.

**Alternative:** D5 first (≈ 25 min), if you prefer to confirm that real-speech memorisation still works with augmentation on.

Per your instruction, neither D4, D5 nor full-data training has been started.
