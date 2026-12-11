# PROJECT_AUDIT.md — V1 streaming hybrid Conformer (audit of 2026-12-07)

Scope: phase 1 of `docs/streaming_hybrid_conformer_22_language_master_prompt.md`. Everything below was read
from source code or measured; nothing was changed in `src/`. Line numbers refer to the files as of this audit.

## Files inspected

| Area | File |
|---|---|
| Model (hybrid RNN-T + CTC) | `src/models/hybrid_rnnt_ctc.py` |
| Conformer block, chunked attention, conv module | `src/models/conformer_ctc.py` |
| Causal conv, ChannelLayerNorm | `src/models/dscnn_gru.py` |
| Features | `src/audio/features.py` |
| Dataset, batching, collate, CMVN | `src/data/packed.py` |
| Tokenizers | `src/text/tokenizer.py` |
| Text normalization | `src/text/normalize.py` |
| Training loop, LR schedule, accumulation, checkpoints | `src/training/train.py` |
| Validation | `src/evaluation/evaluate.py`, `src/evaluation/metrics.py` |
| Greedy CTC decoder | `src/decoding/ctc.py` |
| Packing / merging data | `scripts/phase3_pack_audio.py`, `scripts/v1_merge_packed.py`, `scripts/v1_append_packed.py`, `scripts/phase2_build_manifest.py` |
| Configs | `configs/model_hybrid.yaml`, `configs/data.yaml`, `configs/train_v1_stage1_ctc*.yaml`, `experiments/hybrid_smoke/*.yaml` |
| Tests | `tests/test_hybrid.py`, `tests/test_conformer.py` |

Not present: beam-search decoder, KenLM, standalone streaming inference script (streaming exists as model
methods `forward_chunk` / `stream_rnnt`), any 60db.ai teacher code (`src/teachers/` is empty).

## 1. Architecture (as implemented)

`HybridRNNTCTC` (`hybrid_rnnt_ctc.py:29-52`), preset `h_v1_4x` (`configs/model_hybrid.yaml`):

- log-Mel (B,T,80) → global CMVN (buffers `cmvn_mean/std`) → 2 × `CausalConv1d(k=3, stride 2)` with ReLU between
  → `ChannelLayerNorm` → ReLU → Linear(256→256) → dropout (`_subsample`, lines 74-82). 4× subsampling, 40 ms frames.
- 12 × `ConformerBlock` (`conformer_ctc.py:105-131`): `x + ½FFN(x)` → `x + MHSA(x)` → `x + Conv(x)` → `x + ½FFN(x)`
  → LayerNorm. All sub-modules are pre-LN. d=256, 4 heads, FF 1024, depthwise kernel 9, dropout 0.1.
- Attention: learned relative-position bias per head (`rel_bias`), chunk mask: a frame sees its own chunk
  (8 frames = 320 ms) and 8 previous chunks (64 frames = 2.56 s) (`_attend`, lines 61-65).
- Conv module: pointwise → GLU → causal depthwise conv (left pad only, cacheable) → ChannelLayerNorm → SiLU →
  pointwise. No BatchNorm anywhere.
- CTC head: `Linear(256 → V)` (`self.out`). RNN-T: Embedding + 1-layer LSTM 320, joint 320 → V.
- Measured: encoder 18,536,448 params; CTC head 131,584 (V=512); RNN-T head 1,334,912 (V=512); total 20.0 M.
- Weights: PyTorch default init, no pretrained weights (`random_init: true` in `run_meta.json`).

## 2. Actual training configuration (failed run `stage1_ctc_spm512_lr2p5e-4_wu1500`)

From `configs/train_v1_stage1_ctc_spm512.yaml` and `run_meta.json`: CTC weight 1.0, RNN-T weight 0.0;
AdamW lr 2.5e-4, wd 0.01 (applied to **all** parameters incl. LayerNorm gains and biases, `train.py:131`);
linear warmup 1,500 updates then cosine to 5 % of peak over 77,670 updates (`lr_at`, `train.py:70-74`);
LR set per optimizer update, not per micro-batch (`train.py:238-239`) ✔; 144 s per micro-batch × 2 accumulation;
grad clip 5.0 after `scaler.unscale_` ✔; AMP fp16 on CUDA; SortaGrad in epoch 0; clips 0.5–20 s;
speed perturbation 0.9/1.0/1.1 (one factor per batch, torchaudio resample); SpecAugment 2×F≤27, 5×T≤5 %, CMVN-mean fill.
Evaluation every 3,000 updates; early stopping only after 20,000 updates.

## 3. Tokenizer configuration

- `Tokenizer` (codepoint / cluster): vocab = `[<blank>, <unk>] + sorted(units seen in training text)`
  (`tokenizer.py:52-57`). **IDs depend on the sorted character set** — adding one character re-numbers others.
- `SPTokenizer` (spm): unigram, `character_coverage=1.0`, identity normalization, id 0 = blank (pad piece), 1 = unk
  (`tokenizer.py:104-117`).
- Both are **built implicitly at the start of a run from the training text** (`train.py:107-117`) and stored only in
  the run directory. The checkpoint stores only the tokenizer *path* (`train.py:194`), not the vocabulary,
  configuration or a version.

## 4. Audio preprocessing

`features.py`: decode → float32 → mean over channels → soxr HQ resample if sr ≠ 16 kHz (real resampling) →
non-centered 25 ms Hann frames, 10 ms hop, n_fft 512 → HTK mel 20 Hz–8 kHz, 80 bins → `log(power + 1e-6)`.
Audio is decoded once into int16 PCM by `phase3_pack_audio.py` (same decode). Training computes features under
autocast; measured difference vs fp32 features: mean 0.003, max 0.13 (log units), all finite, max log-Mel 9.3
(no fp16 overflow). CMVN: global mean/std from 500 random training clips (`packed.py:80-94`), applied inside the model.

## 5. CTC loss implementation

`HybridRNNTCTC.loss` (`hybrid_rnnt_ctc.py:113-138`): `self.out(enc).float().log_softmax(-1).transpose(0, 1)` →
(T,B,V) ✔; targets concatenated 1-D with `target_lens` ✔ (`collate`, `packed.py:66-72`); `blank=0` ✔ = tokenizer
blank ✔; input lengths `output_lengths()` match the conv arithmetic (tested: `test_output_lengths_match_logits`);
reduction sum / number of target tokens; `zero_infinity=True`.
Infeasible clips are **removed before training** (`train.py:124-129`): targets with length > output frames or
empty. This check ignores repeated adjacent tokens (needs `L + repeats`); measured impact below is ≤ 0.56 %.
Blank never appears inside targets: SentencePiece id 0 is the pad piece and never emitted by `encode`; the codepoint
tokenizer starts real tokens at id 2.

## 6. Dataset and transcript pipeline

Manifest (`phase2_build_manifest.py`) reads audio **and** text from the same parquet row and decodes the audio to
measure duration. Packing (`phase3_pack_audio.py`) re-reads the same row index and writes PCM + index; parts are
merged by `v1_merge_packed.py` / `v1_append_packed.py` with offset shifts and size asserts.

Measured 2026-12-07: all **241,935** packed V1 training clips have a packed duration equal (±50 ms) to the
manifest duration of the same id, in all 6 sources — no row shift between audio and transcript.

## 7. Streaming implementation

Training uses exactly the streaming attention mask; `forward_chunk` carries attention caches (last 64 normalized
inputs per layer) and conv caches; a new recording starts with `state=None` (no state reuse unless the caller
passes it). Tests run 2026-12-07 with `.venv310gpu`: **23/23 pass**, including streaming == offline (1, 3, 9 chunks),
no lookahead beyond the chunk, limited left context, padding invariance, streaming RNN-T == offline greedy.

## 8. Checkpoints and decoder

`save()` (`train.py:192-195`) stores model, optimizer, GradScaler, state (epoch, batch, update, best), torch CPU RNG,
tokenizer path, preset, n_mels. Missing: training config, tokenizer contents/version, CUDA/numpy/python RNG, the
augmentation generator `gen` (so resume is not bit-exact), milestone checkpoints. `last.ckpt` is overwritten at
each evaluation; `best.ckpt` by macro CER. Greedy CTC decoder: argmax, collapse repeats, drop blanks ✔.
Validation saves only the first 300 hypotheses and only when the score improves; no output-diversity metrics.

## 9. Potential failure points (ranked by evidence — see FAILURE_ANALYSIS.md)

1. **Encoder collapse to an input-independent output** (measured, primary). Cause not yet isolated; candidates:
   target unit (subword vs codepoint), data scale/repetition (9.5 h × 18 passes vs 497 h × <1 pass), data
   composition (new sources), and the 12-layer depth at lr 2.5e-4 (Test 3 at 5e-4 already collapsed on pilot data).
2. Weight decay on LayerNorm / bias parameters — minor, same in Test 4.
3. Feasibility filter ignores repeated tokens — minor (≤ 0.56 % of clips).
4. Train/eval feature precision differs (AMP vs fp32) — measured as negligible.

## 10. Ruled out with evidence

| Suspect | Evidence |
|---|---|
| Audio/transcript row shift | duration match for 241,935/241,935 clips |
| Blank id / layout / log-softmax dim | code read; same path learns in Test 4 |
| Decoder or id mapping | raw logits already identical across clips (FAILURE_ANALYSIS.md) |
| Streaming masks / caches | 23 tests pass |
| fp16 feature overflow | max log-Mel 9.3 < 11.09 |
| Constant or broken features | per-clip normalized feature std 0.6–1.1, all finite |
