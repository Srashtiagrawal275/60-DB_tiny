# D4 results: lower learning rate (1e-4) on E2's 9.5 h clean set (2026-12-09)

**Q1: Does a lower LR prevent front-end collapse? → PASS, narrowly.** Early narrowing still happens, but with the lower LR the representation recovers instead of continuing to shrink.

**Q2: Does the model depend on speech acoustics rather than recording shortcuts? → FAIL overall.**
- **Hindi:** yes, it now listens. Passes both tests in D4.
- **Hinglish:** partly; just below the bar.
- **English:** no. At chance level, and reversing the audio changes nothing. This is true in both D4 and E2.

The two questions were scored independently, on D4 and on E2 at the same updates. The pass rules were fixed in `configs/rc_d4_lr1e-4.yaml` before training. Nothing has been started after D4.

## 1. Setup

- **Config:** `configs/rc_d4_lr1e-4.yaml`.
  - It equals `configs/e2_test4_settings_v1clean.yaml` except `lr: 0.00025 → 0.0001` and `out_dir`, confirmed with `diff`.
  - Same data (v1_e2_train_clean, 5,092 clips, 9.5 h), validation sets, model, tokenizer, warmup 1,500, `schedule_epochs` 200, 25 passes, batch size, augmentation, AMP, clipping, seed and milestones.
- **Training data mix:**

  | Language | Source | Hours |
  |---|---|---|
  | en | NPTEL | 3.80 |
  | hi | Kathbath | 2.21 |
  | hi | Shrutilipi | 1.78 |
  | hi-en | MUCS | 1.71 |

- **Run:** 3,075 updates in 44.7 min. Outputs are in `experiments/rootcause/d4_lr1e-4/`.
- **Starting weights:** D4 u0 = E2 u0, bit-identical (`torch.equal` on every tensor).
- **Provenance:** checksums before the run are in `experiments/rootcause/d4_provenance/sha256_pre_run.txt`. They cover the config, code, tokenizer, data manifests and all E2 checkpoints. All are unchanged after the run.
- **Analysis:** `scripts/rc_d4_analyze.py` (read-only). Output: `experiments/rootcause/d4_analysis.json`.

## 2. Validation CER (v1_val_clean, greedy CTC; reported only, not used in either question)

| Update | E2 (lr 2.5e-4) | D4 (lr 1e-4) | D4 en / hi / hi-en |
|---|---|---|---|
| 500 | 1.000 | 1.000 | blank |
| 1,000 | **0.767** | 0.998 (still blank) | – |
| 1,500 | 0.772 | 0.784 | 0.79 / 0.78 / 0.78 |
| 2,000 | 0.809 | 0.754 | 0.71 / 0.75 / 0.81 |
| 2,500 | 0.829 | 0.820 | 0.73 / 0.83 / 0.90 |
| 3,000 | 0.769 | **0.737** | 0.71 / 0.71 / 0.79 |

- D4 leaves the blank stage about 500 updates later than E2.
- At u3000 it is slightly better (0.737 vs 0.769), but both runs swing by ±0.05 between evals, so this difference is not meaningful by itself.
- D4's best checkpoint on v1_val is 0.8006 at u1500.

## 3. Q1: front-end collapse (24 fixed v1_val_clean clips; same metrics as Stage 1)

| Update | Run | conv1 rank | conv2 rank | **enc_input rank** | enc_input retrieval | **block01 retrieval** | block06 retrieval | block12 retrieval |
|---|---|---|---|---|---|---|---|---|
| 0 | both | 2.69 | 3.87 | 7.67 | 13.5 % | 15.3 % | 9.6 % | 5.7 % |
| 1,000 | E2 | 2.25 | 2.57 | 4.26 | 7.3 % | 1.8 % | 4.2 % | 7.4 % |
| 1,000 | D4 | 2.31 | 2.71 | 4.55 | 7.3 % | 1.3 % | 0.8 % | 0.7 % |
| 2,000 | E2 | 2.16 | 2.83 | 3.29 | 6.4 % | 0.6 % | 0.7 % | 1.6 % |
| 2,000 | D4 | 2.17 | 2.66 | 4.83 | 8.7 % | 4.0 % | 4.1 % | 4.2 % |
| **3,000** | **E2** | 1.96 | 2.59 | **2.88** | 3.5 % | **0.7 %** | 0.4 % | 1.7 % |
| **3,000** | **D4** | 2.19 | 3.03 | **5.19** | 7.6 % | **7.3 %** | 14.1 % | 12.5 % |

**Rule:** enc_input rank ≥ 5 **and** block01 retrieval ≥ 5 % at u3000.
- **E2: FAIL** (2.88 / 0.7 %).
- **D4: PASS** (5.19 / 7.3 %).

**Reading:**
- In **both** runs, the narrowing in the first 1,000 updates (the CTC blank stage) happens the same way: rank 7.7 → about 4.4, block01 retrieval 15 % → 1–2 %.
- After that the runs diverge:
  - **E2 keeps shrinking:** 4.26 → 3.29 → 2.88.
  - **D4 recovers:** 4.55 → 4.83 → 5.19. Block 1 retrieval goes 1.3 → 4.0 → 7.3 %, and blocks 6 and 12 reach 14.1 % and 12.5 %, above where they started.
- conv1 is the same in both runs (about 2.2). The recovery starts at conv2 and the encoder input.
- Sensitivity to 20 dB noise is still above 1 in both runs (D4 conv2 1.21, E2 1.50), so the front-end is still noise-sensitive.
- **Margin is small.** Rank 5.19 against a threshold of 5, from one run with one seed.

**Gradients and updates.** Adam update ÷ weight was measured on one fixed training batch, with no optimizer step.

| Run | conv1 | conv2 | inp | block01 | block06 | ctc_head |
|---|---|---|---|---|---|---|
| E2 u3000 | 2.4e-3 | **3.5e-3** | 2.2e-3 | 2.0e-3 | 2.7e-3 | 1.3e-3 |
| D4 u3000 | 0.9e-3 | **1.3e-3** | 0.8e-3 | 0.6e-3 | 0.6e-3 | 0.5e-3 |

- In D4 the front-end still gets the largest relative update, but its updates are about 2.7× smaller than in E2.
- E2's relative updates rose from u1000 to u3000 (conv2 1.3e-3 → 3.5e-3). D4's peaked at u2000 and then fell.
- **Logged history** (one record per 50 updates):
  - **Clipped records:** D4 6, of which 5 in the first 2,000 updates (3 in updates 0–500, pre-clip up to 19.2). E2 had 2.
  - **Non-finite gradients and AMP skips:** none in either run.
  - **AMP scale:** E2 and D4 both rose from 32,768 to 65,536.

## 4. Q2: does the model listen? (v1_val_clean, 399 clips of 2–15 s; nearest-length same-language partner)

**Measures:**
- **own > other:** % of clips where the clip's own transcript has a lower CTC loss than a same-language clip of similar length. 50 % = chance.
- **reversal penalty:** increase in own-transcript loss when the waveform is played backwards. Microphone, noise floor, spectrum, level and duration are kept; the speech content is destroyed.

| Update | Run | en own>other | en reversal penalty | hi own>other | hi reversal penalty | hi-en own>other | hi-en reversal penalty |
|---|---|---|---|---|---|---|---|
| 0 | both | 47.2 % | 0.00 | 53.9 % | 0.00 | 43.8 % | −0.01 |
| 1,000 | E2 | 50.9 % | 0.02 | 55.8 % | 0.39 | 53.3 % | 0.06 |
| 1,000 | D4 | 61.1 % | −0.01 | 55.2 % | 0.18 | 56.9 % | 0.04 |
| 2,000 | E2 | 54.6 % | −0.02 | 59.1 % | 0.49 | 68.6 % | 0.03 |
| 2,000 | D4 | 59.3 % | 0.03 | 56.5 % | 0.49 | 67.2 % | 0.04 |
| **3,000** | **E2** | 51.9 % | −0.00 | 61.0 % | **0.96** | 59.1 % | 0.04 |
| **3,000** | **D4** | 52.8 % | 0.01 | **83.8 %** | **0.80** | 73.0 % | 0.13 |

**Rule:** own > other ≥ 75 % in every language **and** reversal penalty ≥ 0.5 in every language, at u3000.
- **E2: FAIL.**
- **D4: FAIL.** Hindi passes both tests, Hinglish is just below the bar, English fails at chance.

**Secondary check: channel.** Latin share of letter probability on **non-speech** frames, i.e. what each source's background sound alone suggests:

| Update | Run | NPTEL (en) non-speech / speech | Kathbath (hi) non-speech / speech | MUCS (hi-en) non-speech / speech | Channel index (spread of non-speech) |
|---|---|---|---|---|---|
| 0 | both | 27 / 28 | 26 / 27 | 25 / 27 | 2 |
| 3,000 | E2 | 96 / 72 | 82 / 9 | 83 / 12 | 14 |
| 3,000 | D4 | **94 / 91** | 64 / 5 | 57 / 14 | **37** |

- **E2 passes** the index rule (≤ 20), but only because its non-speech frames lean Latin for every source.
- **D4 fails** it (37). NPTEL's background alone gives 94 % Latin, against 57–64 % for the Hindi sources.

**Reading:**
- **Hindi.** The model clearly uses speech content. In D4 it prefers the right transcript on 84 % of clips, reversed audio costs 0.8 nats per letter, and Hindi speech frames give 95 % Devanagari while Hindi non-speech frames are mixed.
- **Hinglish.** Partial. 73 % own > other, but reversing the audio barely matters (0.13).
- **English (NPTEL).** **No evidence of listening in either run.**
  - Own vs other is at chance (52–53 %).
  - Reversed English audio scores exactly the same as forward (penalty 0.01).
  - NPTEL's non-speech audio alone already selects Latin letters (94 %).

  The model's English output is the English letter prior, triggered by recognising the NPTEL recording channel or the absence of Hindi. It is not based on the words spoken. This holds even though English is the **largest** part of the training data (3.8 h of 9.5 h).

## 5. Answers

**Q1: Yes, as far as this run shows.** Lowering the LR from 2.5e-4 to 1e-4 stopped the continued front-end collapse seen in E2/E5/E6. After the shared early narrowing in the blank stage, the encoder input and Block 1 recovered past both thresholds, and front-end updates became about 2.7× smaller. Limits:
- small margin;
- a single seed;
- only 3,000 updates;
- conv1 itself still narrows, and noise sensitivity is still above 1.

**Q2: Only for Hindi.**
- Hindi: listens.
- Hinglish: partial.
- English: does not listen at all, in either run. A lower LR improved Hindi listening (61 → 84 %) but left English unchanged.

The recording-shortcut concern is **confirmed for English**. Channel and language are perfectly confounded there: all English training audio is NPTEL lectures. The model can lower its English loss without listening.

## 6. What this does not establish (open questions)

Why English is not learned. Three explanations fit the data; D4 cannot separate them:
- **(a) Channel confound.** English = one source, NPTEL. Hindi comes from two sources, so channel alone cannot identify it.
- **(b) Spelling.** English spelling is far from one-letter-one-sound, which is much harder for character CTC than Devanagari, where letters map closely to sounds.
- **(c) NPTEL-specific difficulty.** Lecture recordings, technical vocabulary, and the tight alignment seen in the audit: 12.7 % of NPTEL clips have < 1.3 frames per label.

Also still open:
- Whether the D4 recovery holds over longer training and on the 293 h / 361 h pools.
- Whether conv1's narrowing matters.

## 7. Possible next steps (none started; each needs approval)

- **D6, English channel control.** Add a second English source to break "English = NPTEL" (for example a small, owner-checked Svarah or People's Speech subset). Compare English own > other and reversal penalty. Tests (a).
- **D7, English per-source listening test (read-only).** Score D4 on English clips from a different recording source, such as Svarah or Lahaja-style test audio, if available. This would show whether the model's English is NPTEL-specific. Tests (a) and (c) without training.
- **D4b, longer and/or a second seed.** Confirm Q1 robustness, for example to 6,000 updates.
- **D5 (still pending),** tiny real-speech overfit with augmentation on.

No full-data training, no production-model change and no further experiment has been started.
