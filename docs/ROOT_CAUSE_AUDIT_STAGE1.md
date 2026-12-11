# Root-cause investigation, Stage 1: read-only audit (2026-12-08)

Scope: owner's "Master Plan: Root-Cause Diagnosis" (Rules 1–7). This stage made no parameter updates, changed no checkpoints, configs, datasets or manifests, and started no training.

New files:
- `scripts/diag_listening.py`, `scripts/rc_math_checks.py`, `scripts/rc_layerwise.py`, `scripts/rc_gradflow.py`, `scripts/rc_channel_shortcut.py`
- Outputs in `experiments/rootcause/`: math_checks.json, layerwise.json, layerwise_e2.json, gradflow.json, channel_shortcut.json
- D1, prepared but **not run**: `scripts/rc_d1_make_synth.py`, `configs/rc_d1_synthetic.yaml`

## 1. Code audit (current code, file:line)

| Component | Location | Finding |
|---|---|---|
| Audio decode / resample | `src/audio/features.py:22-28` | Mono average. soxr HQ resampling to 16 kHz when needed. Packed PCM is int16 → /32768 (`src/data/packed.py:33-41`). OK. |
| Log-Mel | `src/audio/features.py:39-74` | 25 ms Hann window, 10 ms hop, n_fft 512, 80 HTK mels 20 Hz–8 kHz, not centered (causal), `log(power + 1e-6)`. OK. |
| CMVN | `src/data/packed.py:119-133` (estimate), `src/models/hybrid_rnnt_ctc.py:74-75` (apply), `src/training/train.py:207-210` | Global per-mel mean/std from 500 seeded training clips, stored as model buffers and restored on resume. OK. |
| Subsampling | `hybrid_rnnt_ctc.py:34-38, 74-82`; `CausalConv1d` `src/models/dscnn_gru.py:27-42` | 2 × Conv1d(k=3, stride 2), with the 80 mels treated as channels. ReLU between them, **no normalisation between conv1 and conv2**, then ChannelLayerNorm → ReLU → Linear(256→256) → dropout. Encoder frame j sees feature frames ≤ 4j. |
| Conformer block | `src/models/conformer_ctc.py:105-131` | x + ½FFN → x + MHSA → x + Conv → x + ½FFN → LayerNorm, each module pre-norm. Standard Conformer. |
| Attention mask | `conformer_ctc.py:52-68` | Chunk 8 frames, 8 left chunks (2.56 s), learned relative bias (`:46`), padding key mask. Verified (M3, M4). |
| Conv module | `conformer_ctc.py:87-102` | Padding zeroed before pw1 (`:98`), GLU, causal depthwise k=9, LayerNorm instead of BatchNorm, SiLU, pw2. OK. |
| CTC head / loss | `hybrid_rnnt_ctc.py:41, 113-124` | Linear → fp32 log_softmax(-1) → (T,B,V) → `F.ctc_loss(blank=0, sum, zero_infinity=True)` / number of target tokens. Verified (M6, M7). |
| Tokenizer | `src/text/tokenizer.py:42-120`; `tokenizers/cp_test4_v1.json` | Codepoints, 0 = `<blank>`, 1 = `<unk>`, 101 ids. Verified (M9). |
| Lengths | `packed.py:114-116`, `hybrid_rnnt_ctc.py:59-63` | Verified exactly (M1, M2). |
| Feasibility filter | `train.py:172-177` | Ignores adjacent repeats. 135 impossible clips stay in the E5/E6 pool; their loss is zeroed by zero_infinity. |
| Greedy decoder | `src/decoding/ctc.py:5-16` | argmax → collapse repeats → drop blank. Verified (M8). |
| Optimizer | `train.py:179` | AdamW(lr, wd 0.01) on **all** parameters, including LayerNorm weights, biases and rel_bias. |
| LR schedule | `train.py:107-111, 185-189` | Linear warmup, then cosine to a 5 % floor over `schedule_epochs` (40 passes in E5/E6). In practice the LR stays at peak: 2.48e-4 at u11000. |
| AMP / clipping | `train.py:180-182, 435-483` | autocast covers **feature extraction too** (`:435-436`), so training features use fp16 matmul while eval features are fp32. scaler.unscale_ → clip_grad_norm_(5.0) → scaler.step. Order correct. |
| Augmentation | `train.py:38-71, 430-442` | Speed perturb {0.9, 1, 1.1} per batch. SpecAugment 2 freq masks ≤ 27 bins, 5 time masks ≤ 5 %, filled with the CMVN mean. OK. |
| detach / no_grad | grep over `src/models`, `src/audio`, `src/data` | Only on streaming and decoding functions and CMVN estimation. None in the training path. |

## 2. Mathematical checks (`experiments/rootcause/math_checks.json`, E6 ckpt_u007000)

| Check | Result | Evidence |
|---|---|---|
| M1 feature lengths | PASS | 0 mismatches across 290 lengths |
| M2 encoder output lengths | PASS | 8/8 clips |
| M3 padding invariance | PASS | Max logit difference between single-clip and batched inference is 1.5e-4 |
| M4 causality / chunk mask | PASS | Perturbing features from frame F leaves every frame that must not see F at **exactly 0.0** change. The first frame that changes is exactly the first one allowed to see F (3 cases). |
| M5 streaming = offline | PASS | Max difference 1.3e-4 over 184 frames |
| M6 CTC vs brute-force enumeration | PASS | Targets [1,2], [1,1] (repeat), [2] match to 1e-6. Infeasible repeat case → inf. |
| M7 model.loss layout | PASS | Equals a manual per-clip (T,B,V) computation (3.21768). Blank 0 = `<blank>`. |
| M8 greedy decoder | PASS | [0,1,1,0,1,2,2,3] → [1,1,2,3] |
| M9 tokenizer round trip | FAIL (minor) | 252 of 154,615 clips contain 293 `<unk>` tokens: ऱ, ऩ, ङ, ऍ, µ, σ, ω, Devanagari digits. 0 blank ids in targets. |
| M10 feasibility incl. repeats | info | 135 clips (134 NPTEL, 1 MUCS) kept in training but impossible. They produce zero loss and zero gradient. 495 others are filtered. |
| M11 gradient reaches all parameters | PASS | No None, zero or non-finite gradients (RNN-T head excluded, weight 0) |
| fp16 features (earlier check) | PASS | Max mel energy 13,773 < 65,504. fp16 vs fp32 log-Mel difference ≤ 0.17. |
| Audio↔text pairing (earlier check) | PASS | Correlation of duration with text length: 0.61–0.96 per source (shuffled pairing: 0.00) |

## 3. Can the code learn to listen at all?

Yes, at least by memorising. On its 40 training clips, the E1 model prefers each clip's own transcript over another clip's transcript **100 %** of the time. Losses: own 0.0, other clip's text 12.7–15.1, silence 7.2–8.4.

The E6 u7000 model prefers its own transcript on only **54–70 %** of clips (chance is 50 %), on both training and validation clips.

## 4. Layer-wise acoustic information (Rule 4; 24 fixed v1_val_clean clips)

**Metrics:**
- **retrieval:** add 20 dB white noise; for each speech frame, is the nearest frame among all clean frames the same clip and time (±1 frame)?
- **eff_rank:** participation ratio, i.e. how many dimensions the frames actually use.
- **rel_change:** how much 20 dB noise changes the output, relative to the output's size.

| Checkpoint | conv1 rank | conv2 rank | enc_input rank | enc_input retrieval | block01 retrieval | conv2 rel_change |
|---|---|---|---|---|---|---|
| random init (E5 u0) | 2.73 | 4.20 | **7.49** | 12.5 % | **14.4 %** | 0.98 |
| E5 u1000 | 2.24 | 2.68 | 3.71 | 6.2 % | **0.8 %** | 1.28 |
| E5 u3000 | 2.09 | 2.76 | 3.04 | 3.8 % | 1.7 % | 1.49 |
| E6 u5000 | 1.83 | 2.28 | 2.96 | 2.9 % | 0.6 % | 1.31 |
| E6 u7000 | 1.49 | 1.73 | **1.77** | 2.7 % | 1.1 % | 1.15 |
| E6 u11000 (collapsed) | 1.68 | 1.86 | 1.73 | 1.6 % | 0.6 % | 0.89 |
| E2 u0 (9.5 h run) | 2.69 | 3.87 | 7.67 | 13.5 % | 15.3 % | 0.94 |
| E2 u1000 | 2.25 | 2.57 | 4.26 | 7.3 % | 1.8 % | 1.17 |
| E2 u3000 | 1.96 | 2.59 | 2.88 | 3.5 % | 0.7 % | 1.50 |
| E1 u4000 (memorised 40 clips) | 6.47 | 17.74 | **40.22** | 14.3 % | 14.7 % | 1.15 |

The CMVN log-Mel input itself has rank 2.4–2.5, because log-Mel bins are highly correlated. Spectral-shape detail lives in its small-variance directions.

**Earliest failing stage:**
- The **front-end** (conv1 → conv2 → encoder input) narrows to about 2–3 effective dimensions during real-speech training.
- **Block 1** loses frame-specific detail almost entirely within the first 1,000 updates: retrieval falls from 14 % to < 2 %.
- This happens the same way on 9.5 h (E2) and on 293 h (E5/E6), so it is **not** caused by data size or ordering.
- The same front-end **widens** to rank 40 when it is forced to memorise (E1), so the code can represent detail.
- In the trained models, the front-end reacts to 20 dB noise *more* strongly than random init (conv2 1.3–1.5 vs 0.98). It amplifies non-speech detail.

The deep blocks (8–12) recover some frame distinctness in E5 u3000 and E6 u5000 (retrieval 6–9 %), but by E6 u7000 that is gone too (1.2 %).

## 5. Gradient flow (Rule 5; `gradflow.json`; one fixed 14-clip batch, fp32, no optimizer step)

| Checkpoint | Loss | Total grad | conv1 | conv2 | block01 | block06 | ctc_head | d loss / d input | Adam update ÷ weight (conv2 / block06 / ctc) | AMP skip? |
|---|---|---|---|---|---|---|---|---|---|---|
| random init | 7.88 | 15.2 | 1.85 | 4.91 | 5.12 | 3.30 | 6.47 | 0.0095 | – | no |
| E5 u1000 | 3.27 | 2.03 | 0.85 | 0.98 | 0.41 | 0.12 | 1.29 | 0.034 | 1.3e-3 / 3.9e-4 / 6.5e-4 | no |
| E5 u3000 | 2.95 | 1.22 | 0.61 | 0.58 | 0.39 | 0.11 | 0.55 | 0.067 | 1.8e-3 / 1.1e-3 / 9.9e-4 | no |
| E6 u5000 | 2.99 | 1.97 | 0.81 | 0.79 | 0.82 | 0.35 | 0.57 | 0.078 | 2.6e-3 / 1.7e-3 / 1.2e-3 | no |
| E6 u7000 | 3.01 | **10.98** | **8.32** | 4.91 | 3.00 | 1.01 | 0.59 | **1.76** | **4.6e-3** / 2.2e-3 / 1.1e-3 | no |
| E6 u9000 | 3.12 | 2.99 | 1.80 | 1.50 | 1.09 | 0.11 | 0.83 | 0.31 | 1.9e-3 / 3.7e-4 / 1.3e-3 | no |
| E6 u11000 (collapsed) | 3.58 | 1.64 | **0.001** | **0.001** | 0.001 | 0.20 | 1.03 | **0.0002** | 2.4e-6 / 3.3e-4 / 1.1e-3 | no |

Logged history (E5 + E6, one record per 50 updates, per 1k updates):
- Clipped records: 0, 0, 0, 0, 1, 0, 2, 5, 10, 10, 4.
- Maximum subsampling gradient: 4.2 → 2.6 → 4.4 → 2.3 → 4.7 → 3.1 → 6.9 → **32.9 → 37.2 → 40.4** → 32.4.
- Minimum AMP scale: 65,536 → 16,384 (6k) → 4,096 → 1,024 → 256.
- No zero or non-finite gradients in any healthy checkpoint.

**Earliest layer with unstable gradients:** the **front-end (conv1/conv2)**.
- It gets the largest relative updates from u1000 on (about 2–4× block06).
- It carries every large gradient spike.
- At u7000, the loss is ~25× more sensitive to the input features than at u5000 (input gradient 1.76 vs 0.078).
- After the collapse it is **dead**: gradient 0.001 and input sensitivity 0.0002. The model no longer depends on the audio at all.

## 6. Channel shortcut check (`channel_shortcut.json`)

We fed only the **non-speech** frames of each clip (frames below the clip's 25th energy percentile) and measured which script gets the letter probability. Values are the Latin share of letter probability.

| Checkpoint | NPTEL non-speech / speech | Kathbath non-speech / speech | MUCS non-speech / speech |
|---|---|---|---|
| random init | 27 % / 28 % | 26 % / 27 % | 25 % / 27 % |
| E5 u3000 | **90 %** / 88 % | 43 % / 7 % | 31 % / 19 % |
| E6 u7000 | **82 %** / 80 % | 49 % / 8 % | 44 % / 10 % |
| E2 u3000 | 96 % / 72 % | 82 % / 9 % | 83 % / 12 % |

For NPTEL, the non-speech audio alone already selects English, and the speech frames add nothing. For the Hindi sources the script choice comes from the speech frames. This is consistent with a **partial channel shortcut for NPTEL**, but it is not proven: the "non-speech" frames of continuous lectures may still contain weak speech.

## 7. Conclusions

### Confirmed bugs
- **None in the core math.** Lengths, CTC, masks, causality, streaming, decoder and gradient reachability were all verified.
- **Minor confirmed defects** (not the cause of the failure):
  - (a) the feasibility filter ignores repeats: 135 dead clips, already excluded in the v2 pool;
  - (b) 293 `<unk>` tokens in 252 clips;
  - (c) the LR schedule is effectively flat for the length of every diagnostic run.

### Confirmed observations
1. During real-speech training, the convolutional front-end and block 1 lose frame-level acoustic detail. Their effective rank shrinks from about 7.5 to about 2–3 within the first 1,000 updates, and the same happens on 9.5 h and 293 h. The model ends up encoding mostly "speech activity + coarse language" — exactly what the letter-prior babble needs.
2. The front-end is the most unstable gradient site, and it is where the E6 collapse began and ended (dead front-end).

### Suspected (not proven)
- **S1 (main hypothesis).** The CTC letter-prior shortcut is reachable through a low-rank front-end code. The recipe pushes the front-end into it early and never lets it out:
  - the LR stays high and flat;
  - the front-end gets the largest relative updates;
  - there is no normalisation between conv1 and conv2.

  Evidence: §4 and §5. Missing: a run in which one recipe change keeps the front-end rank and retrieval up.
- **S2.** A partial NPTEL channel shortcut (§6). Missing: a channel-matched control.
- **S3.** Weight decay is applied to norms and biases (`train.py:179`), and training features are computed in fp16 while eval features are fp32 (`train.py:435-436`). Both are minor and not expected to be the main cause.

### Missing evidence
- A **healthy real-speech reference**. No checkpoint in this project generalises, so the retrieval and rank values have no "good" target. E1 only memorises; its held-out CER is 0.81.
- Whether the front-end narrowing is the **cause** of the plateau or a **symptom** of the CTC shortcut. This needs an intervention: one change that keeps the front-end wide, followed by a check of whether listening improves.
- Whether the architecture plus recipe can learn a **generalising** acoustic mapping at all. D1 answers this.

## 8. Experiment designs (Rule 6). None run; each needs approval; one at a time.

| ID | Hypothesis | Single controlled variable | PASS | FAIL | Time |
|---|---|---|---|---|---|
| **D1** synthetic | The unchanged model + recipe can learn a generalising spectral-to-symbol mapping | Data only. 20 equal-energy two-tone "letters", noise, jitter; everything else as in E2. | Test CER ≤ 0.10 by u2000 | Test CER > 0.50 at u2000 | ≈ 20–30 min |
| D2 gradient flow | (tool) | Read-only on each new checkpoint | – | – | done (scripts/rc_gradflow.py) |
| D3 representation | (tool) | Read-only on each new checkpoint | – | – | done (scripts/rc_layerwise.py) |
| D4 lower LR | A smaller LR keeps the front-end from narrowing and lets the model listen | E2 config, lr 2.5e-4 → 1.0e-4 | At u3000: enc_input rank ≥ 5, block01 retrieval ≥ 5 %, prefers own transcript ≥ 75 %, clean CER < 0.767 (E2 best) | Same narrowing as E2 (rank ≤ 3, retrieval < 2 %) | ≈ 40 min |
| D5 tiny overfit with augmentation | Memorisation uses acoustics, not timing | E1 config + E2's augmentation (speed perturb + SpecAugment) on the same 40 owner-verified clips | Train CER ≤ 0.05 by u4000, prefers own transcript 100 % | Train CER > 0.3 | ≈ 25 min |

**Recommended next: D1.**
- It is the cheapest test, and it uses the actual model, front-end, tokenizer, CTC and E2 recipe.
- It answers the open question "can this system learn a generalising acoustic mapping?".
- If it **fails**, the defect is in the model or recipe, and we can investigate it on a 20-minute loop with D2/D3, then test the fix with D4-style single changes.
- If it **passes**, the system can listen. The problem is then specific to real speech under this recipe, and D4 is next.

Note on the LR schedule: D1 keeps E2's `schedule_epochs: 200`. With a 2.3 h training set, the LR in updates warms up identically (1,500 updates) and is still about 97 % of peak at u2000, the same as E2 at u2000.

### Commands for D1 (after approval)
```
.venv310gpu/Scripts/python.exe scripts/rc_d1_make_synth.py
.venv310gpu/Scripts/python.exe -u -m src.training.train configs/rc_d1_synthetic.yaml
```
- Writes **new** files only: `D:/STT-60db-data/packed/rc_d1_synth_{train,test}.*` (about 300 MB) and `experiments/rootcause/d1_synthetic/`.
- The generator refuses to overwrite existing files.
- Then run `scripts/rc_gradflow.py` and `scripts/rc_layerwise.py` with the D1 checkpoints as read-only follow-ups.
