# Architecture redesign — Part 1: audit and research (2026-12-14)

Owner brief: "Architecture Redesign: Compact Multilingual Streaming ASR" (pasted 2026-12-14). This document is the
pre-implementation audit (brief §2) and reference verification (§3). Confirmed facts are separated from hypotheses.
Nothing existing was modified; checks are read-only. New scripts: `scripts/arch_audit_checks.py`
(→ `experiments/arch_redesign/audit_checks.json`).

## 1. What exists (actual paths)
| Item | Path | Notes |
|---|---|---|
| Current model | `src/models/hybrid_rnnt_ctc.py`, preset `h_v2_4x` in `configs/model_hybrid.yaml` | 19.63 M params; 2 causal Conv1d stride-2 (mel bins as channels) → Linear → 12 Conformer blocks (d256, 4 heads, ff1024, kernel 9, chunk 8 = 320 ms, left 8 chunks = 2.56 s) → CTC head; RNN-T head (LSTM 320 + joint 320) present |
| Conformer block | `src/models/conformer_ctc.py` | pre-LN macaron, chunked attention with learned relative bias, causal depthwise conv + LayerNorm, final LayerNorm |
| GRU baseline | `src/models/dscnn_gru.py`, `configs/model.yaml` preset `small`; run `experiments/phase4/run1_small` | 0.50 M params |
| Features | `src/audio/features.py` (LogMel 80, 25 ms / 10 ms), CMVN inside the model, estimated on training clips | same code in train and eval |
| Losses | `src/training/train.py` (CTC: `nn.CTCLoss(zero_infinity=True)`, mean over batch of loss/target length); `HybridRNNTCTC.loss` (CTC + torchaudio `rnnt_loss`, sum / tokens) | V3 trained CTC only (`rnnt_weight: 0`) |
| Tokenizer | `src/text/tokenizer.py`; V3 uses `tokenizers/cp_test4_v1.json` (codepoint, 101 ids incl. blank 0, unk 1) | SentencePiece mode exists (`SPTokenizer`) |
| Normalisation | `src/text/normalize.py` tn-v1 (NFC, danda/ZWJ removal, Latin lower-case, punctuation → space) | |
| Decoding | `src/decoding/ctc.py` greedy; RNN-T greedy + streaming in the model | |
| Streaming | `forward_chunk` / `stream_rnnt` in the model (no separate `src/streaming` code; package empty) | `src/deployment` empty: no export path yet |
| V3 run | `experiments/v3/gate_run/` (run_meta, train_log, diag_log, ckpts), reports `docs/V3_GATE_RESULTS.md` | |

## 2. Audit questions
| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | CTC target lengths valid? | **Yes, but tight.** 6 / 27,533 V3 clips infeasible (dropped by the trainer). Encoder frames per needed label (labels + repeats), 4x / codepoint: median 2.23 hi, 1.96 hinglish, 1.94 en; 1st percentile 1.16–1.23 | `audit_checks.json`; `run_meta.json` (`train_dropped… = 6`) |
| 2 | Repeats and blank handled? | **Yes.** CTC = brute-force enumeration incl. repeats (M6); blank id 0 = `<blank>`, never in targets (M7, M9) | ROOT_CAUSE_AUDIT_STAGE1 §2 |
| 3 | Same tokenizer in training and decoding? | **Yes.** Run's `tokenizer.json` sha256 = `tokenizers/cp_test4_v1.json` used by every evaluation | sha256 compared 2026-12-14 |
| 4 | Hindi combining marks / Unicode? | **Yes for V3.** tn-v1 applies NFC; codepoint ids cover every character of V3 train + eval (0 unknown tokens over 31,000 clips). Earlier pools: 252 clips with `<unk>` (minor defect, not in V3) | V3 loader check; STAGE1 M9 |
| 5 | Transcript/audio alignment errors? | **No systematic error found.** Duration–length correlation per source 0.61–0.96 (shuffled 0.00); NISP Hindi re-aligned (0.93); owner listening 69/70 accepted, 1 extra-words clip dropped | STAGE1; VAANI_AUDIT §9, §11 |
| 6 | Examples contributing gradients? | **Yes.** Loss uses `zero_infinity=True`, so only infeasible clips (6, already filtered) could give zero; no skipped AMP steps in V3 (0 / 80 logged), 1 clipped step | `diag_log.jsonl` |
| 7 | Gradients reach front-end and all stages? | **Yes.** M11 (no None/zero/non-finite grads); V3 per-group grad norms 0.15–0.91, relative update ≈ 3.5e-4 per step for every group | STAGE1 M11; V3 diag u2050 |
| 8 | Representations differ between recordings? | **Yes in V3** (not collapsed): time-variation 0.70–0.89 at layers 0/1/6/12 by u4000; but cross-clip cosine at layer 12 is still 0.87 | V3 `diag_log` representation records |
| 9 | Silent truncation / wrong lengths? | **No.** Feature/encoder lengths exact (M1, M2); padding invariance 1.5e-4 (M3); `max_train_seconds` 20 and V3 clips ≤ 20 s | STAGE1 |
| 10 | Train/eval preprocessing consistent? | **Yes.** Same LogMel + in-model CMVN; V3 uses `features_fp32` in training (eval is fp32) | `train.py`, gate eval |
| 11 | Augmentation making train-set evaluation hard? | **No.** Training clips decoded without augmentation: CER 0.669 hi / 0.685 hinglish / 0.751 en = held-out 0.673 / 0.688 / 0.752. **The model under-fits its own training data** | 2026-12-14 check (300 train clips per language) |
| 12 | Greedy decoding a separate failure? | **No.** Prefix beam 8 vs greedy on 200 Vaani clips per language: CER −0.007/−0.008/−0.030, WER slightly worse. Outputs: 70–76 % blank frames; **13–18 % adjacent repeated tokens vs 0.03–2.4 % in the references** (stutter) | `audit_checks.json` |
| 13 | Is the GRU genuinely better under the same conditions? | **No, not comparable.** GRU run1_small: 0.50 M params, pilot 9.5 h data, **22,000 updates (~100 passes)**, lr 1e-3, **no augmentation**, CPU → CER 0.635 but **WER 0.973**. Conformers: 3,000–7,000 updates, lr 1e-4–5e-4, with augmentation, CER 0.78. Different budgets; neither produced words | `phase4_compare.py` 2026-12-14 |

## 3. Confirmed defects vs hypotheses
**Confirmed defects (implementation):** none that explains the failure. Minor: `<unk>` characters in older pools
(not V3); `src/streaming` and `src/deployment` are empty (no export/runtime path exists yet — a gap, not a bug).

**Confirmed observations:**
1. **Under-fitting:** V3 train CER = held-out CER (0.67). The model is not memorising anything; this is an
   optimisation/capacity-use problem, not overfitting and not (only) a data-coverage problem.
2. **Slow learning:** V3 CER flat from u2000 to u3000 (0.70), last gain only during LR decay; relative weight
   update ≈ 3.5e-4/step at lr 1e-4. Total audio seen ≈ 7.5 passes of 42.7 h.
3. **Front-end weakness:** two 1-D convolutions over mel-as-channels; earlier runs lost front-end rank
   (7.5 → ~3) early (STAGE1 §4); V2 LayerNorm/fp32 fixes stopped the collapse but not the plateau.
4. **Tokenizer interaction:** spm-512 alone turned a learning run into collapse under the old recipe (E3);
   codepoint learns but gives a tight CTC budget (~2 frames/label) and long label sequences.
5. **Stuttering output** (13–18 % repeated tokens) = poorly localised CTC spikes.
6. **Data shortcut** (V3 report) is reduced by balanced shared sources but not removed.

**Hypotheses (not proven; each needs a controlled test):**
- H1 optimisation budget / LR too low for from-scratch training (AdamW 1e-4, 4,000 updates).
- H2 front-end too weak (Conv1d over mel channels vs 2-D conv subsampling used by Conformer/Zipformer recipes).
- H3 architecture: plain Conformer with AdamW trains poorly at this scale/data; Zipformer2 + ScaledAdam is
  designed for exactly this (stable from-scratch training with scale-invariant updates, Balancer/Whitener).
- H4 output units: codepoint-CTC at 40 ms is tight; subword units + RNN-T could help — but spm collapsed before.
- H5 augmentation strength (channel + SpecAugment + speed) slows fitting on 43 h.
These are tested by the fit test (brief §6: small clean subset, no augmentation, train = eval examples).

## 4. Zipformer2 reference verification
Reference: k2-fsa/icefall `egs/librispeech/ASR/zipformer/` at commit `27e14b33` (2026-06-05), Apache-2.0, copied
read-only to `third_party_reference/icefall_zipformer_2026-12-14/` (zipformer.py 2,465 lines, scaling.py 1,927,
subsampling.py 421, optim.py 1,237, model.py, decoder.py, joiner.py, train.py, LICENSE). Not executed from there.
Structure confirmed in the source: `Conv2dSubsampling` (→ 50 Hz) → `Zipformer2` with 6 stacks at downsampling
(1,2,4,8,4,2) via `DownsampledZipformer2Encoder` / `SimpleDownsample` / `SimpleUpsample`, `BypassModule`,
`Zipformer2EncoderLayer` (FeedforwardModule ×3, NonlinAttention, SelfAttention reusing
`RelPositionMultiheadAttentionWeights`, causal chunked `ConvolutionModule` ×2, BiasNorm), output downsample 2
(→ 25 Hz = 40 ms frames), streaming via `streaming_forward` with cached states, chunk-wise training
(`chunk_size`, `left_context_frames`). Training relies on **ScaledAdam + Eden** (optim.py) and on scaling.py's
Balancer/Whiten/ScheduledFloat — these are part of the recipe, not optional extras.
Dependencies: `k2` only for SwooshL/SwooshR CUDA kernels (pure-PyTorch formulas exist in scaling.py) and for the
**pruned RNN-T loss** (model.py). k2 has no Windows build → pruned RNN-T unavailable on the laptop; use
torchaudio `rnnt_loss` (full lattice; memory-bounded batches) — recorded as a risk.

## 5. Addendum (same day, during implementation) — facts found, not assumptions
1. **Tokenizer study** (`scripts/tokenizer_study.py` → `experiments/arch_redesign/tokenizers/tokenizer_study.json`;
   tokenizers trained on the 27,533 `v3_gate_train` transcripts only, 390k words, 21.9k distinct words):

   | Tokenizer | tokens/word (train hi / hi-en / en) | frames/token @25 Hz, median (train) | clips with < 2 frames/token | unk (worst eval set) | words split into single characters, NISP-hi / CV-hi (out-of-domain) | pieces seen < 100× in train |
   |---|---|---|---|---|---|---|
   | codepoint `cp_test4_v1` (101) | 4.37 / 4.44 / 5.22 | 2.19 / 1.95 / 1.94 | **36–54 %** (Vaani eval 45–64 %) | 0.04 % | 99.7 % (by definition) | — |
   | SPM unigram 1024 | 1.59 / 1.45 / 1.75 | 6.4 / 6.1 / 6.4 | 0–0.01 % | 0.69 % (Svarah) | 12.4 % / 14.5 % | 216 |
   | SPM unigram 1536 | 1.48 / 1.34 / 1.54 | 6.8 / 6.5 / 7.2 | 0 % | 0.77 % | 7.8 % / 10.0 % | 644 |
   | **SPM BPE 1024** | 1.61 / 1.49 / 1.82 | 6.2 / 5.9 / 6.0 | 0 % | 0.72 % | **8.6 % / 9.1 %** | **118** |
   | SPM BPE 1536 | 1.47 / 1.36 / 1.62 | 6.8 / 6.5 / 6.8 | 0 % | 0.79 % | 5.2 % / 5.7 % | 385 |

   Vocabularies are ~50 % Devanagari / ~50 % Latin pieces. Choice for arm C2: **BPE 1024** (frozen as
   `tokenizers/spm_bpe1024_v3_v1.json/.model`, sha256 `ad9066db…07e1`, round-trip exact on all training text):
   fewer rare pieces than 1536 (sparser gradients per piece are a known risk on 43 h; the E3 spm-512 collapse is
   the local precedent), lower out-of-domain character-splitting than unigram 1024. Caveat: the vocabulary is
   learned from only 390k words of image-description-heavy text; out-of-domain text needs 2.2–2.6 tokens/word.
   Codepoint stays as arm C1 so the tokenizer effect is measured, not assumed.
2. **icefall initialises the layers of a stack as deep copies of one layer** (`copy.deepcopy`), so all layers of a
   stack start identical; ONNX export of an *untrained* model de-duplicates them (file ~half size). Size
   measurements must use distinct weights (done in `scripts/export_zipformer2_onnx.py --random-init`).
3. `Zipformer2EncoderLayer.bypass_scale` (2,560 params here) is unused in the reference itself ("TODO: remove it").
4. **Feature front-end vs sherpa-onnx:** sherpa-onnx computes kaldi-style fbank internally; this project trains on
   its own `LogMel` (hann window, no pre-emphasis/dither, natural-log power). A sherpa-onnx app fed with its own
   features would NOT match training. Decision needed before the real training run (see
   `MOBILE_EXPORT_AND_QUANTIZATION.md` §4).
5. Streaming Zipformer2 needs **130 ms of feature look-ahead** (Conv2dSubsampling: 7 frames + ConvNeXt 3 frames
   @50 Hz) on top of the 320 ms chunk.
