# Mobile export and quantisation — arm C (Zipformer2 transducer), 2026-12-14

Status: **export path built and measured on an untrained model** (random weights made distinct). Size and speed do
not depend on training; INT8 *accuracy* does and is unmeasured until a trained checkpoint exists.

## 1. Pipeline (`scripts/export_zipformer2_onnx.py`)
Follows icefall `export-onnx-streaming.py` (commit 27e14b33; copy in `third_party_reference/`):
`convert_scaled_to_non_scaled` (Balancer/Whiten/Dropout3/ScaleGrad → Identity) → three ONNX graphs, opset 13,
dynamic batch: **encoder** (streaming chunk: 45 feature frames + all cached states in → 8 encoder frames
projected to joiner dim + new states out; this project's CMVN folded in), **decoder** (last 2 tokens → projected
decoder output), **joiner** (sum → tanh → logits). Metadata keys as icefall/sherpa-onnx (`model_type=zipformer2`,
`decode_chunk_len=32`, `T=45`, layer/dim/head/kernel lists, `left_context_len`, decoder `context_size`).
INT8 = onnxruntime `quantize_dynamic`, QInt8 weights, MatMul (encoder, joiner) and MatMul+Gather (decoder), as icefall.
Environment: onnx 1.16.2, onnxruntime 1.18.1 installed into `.venv310gpu` with `--no-deps` plus their missing
pure-Python deps (protobuf 4.25.5, flatbuffers, coloredlogs, humanfriendly, pyreadline3); numpy/torch unchanged.

## 2. Measured (`experiments/arch_redesign/export_random_v1024/report.json`, V = 1024)
| | fp32 | INT8 |
|---|---|---|
| Files (encoder / decoder / joiner) | 62.91 / 1.26 / 1.00 MiB | 19.09 / 0.33 / 0.26 MiB |
| **Total** | 65.17 MiB | **19.67 MiB = 20.63 MB** |
| Encoder vs PyTorch streaming (10 chunks) | max abs diff 1e-6, cosine 1.000000 | max 0.17, mean 0.038 (ref mean 0.31), cosine 0.9915 |
| Decoder vs PyTorch | 0 | max 0.009 (ref mean 0.048) |

CPU streaming benchmark (`scripts/ort_stream_bench.py`, separate process without PyTorch, 59.5 s synthetic audio,
encoder per chunk + greedy-loop joiner/decoder calls; laptop AMD Ryzen "Family 23 Model 96", Windows):
| | threads | RTF | chunk compute mean / p95 (per 320 ms chunk) | working set before load → after load → peak |
|---|---|---|---|---|
| INT8 | 1 | **0.050** | 16.1 / 16.6 ms | 39 → 110 → 118 MB |
| INT8 | 2 | 0.047 | 15.0 / 15.9 ms | 39 → 111 → 119 MB |
| INT8 | 4 | 0.049 | 15.7 / 18.8 ms | 39 → 111 → 120 MB |
| fp32 | 1 | 0.057 | 18.3 / 19.6 ms | 39 → 198 → 207 MB |

Algorithmic latency: 320 ms chunk + 130 ms feature look-ahead = **450 ms before compute**; compute ≈ 16 ms per chunk
on this laptop. **Phone numbers are NOT measured** (no device here): expect a mid-range phone core to be several
times slower than this laptop core; still far below real time at RTF 0.05 here, but this must be measured on the
target phone (sherpa-onnx Android demo or onnxruntime-mobile) before any claim.

## 3. Size margin
The brief's ≤ 20 MB is met in MiB (19.67) but not in decimal MB (20.63). Options, to decide on a trained model
(quantisation error depends on trained weight distributions; random weights are not representative):
1. Also quantise Conv nodes (subsampling + depthwise convs, 1.26 MiB fp32) → ≈ 18.7 MiB; check WER impact.
2. Smaller preset (PARAMETER_BUDGET §4 "smaller fallback", −0.29 M params ≈ −0.3 MiB).
3. Keep as is if the owner's 20 MB means MiB / "about 20 MB".
Static (calibrated) INT8 or per-channel weights are possible later if dynamic INT8 loses accuracy.

## 4. Feature front-end — decision needed before the real training run
sherpa-onnx computes its own kaldi-style 80-bin fbank (kaldi-native-fbank: povey window, pre-emphasis, Kaldi mel
conventions) inside the runtime. This project's models are trained on `src/audio/features.py` LogMel (hann window,
n_fft 512, no pre-emphasis, no dither, natural-log power + 1e-6). Feeding sherpa-onnx's features to a model trained
on LogMel would be a train/deploy mismatch. Options:
- **(a)** Switch training features to a kaldi-compatible fbank (e.g. `torchaudio.compliance.kaldi.fbank` with
  sherpa-onnx's settings) for the new architecture **before** the stage-2 pilot — a recipe change (one variable),
  needs owner approval; then the model runs unmodified in sherpa-onnx.
- **(b)** Keep LogMel and ship our own feature code in the app (onnxruntime-mobile + custom front-end, or a LogMel
  ONNX graph); sherpa-onnx's runtime then cannot be used as-is.
Not decided; the fit test is unaffected (it measures learning, not deployment).

## 5. Not yet done
- Export + INT8 equivalence on a **trained** checkpoint: greedy transcript equality PyTorch vs ORT fp32 vs ORT INT8
  and WER delta on held-out sets.
- Loading in sherpa-onnx itself (not installed; metadata follows the icefall format it reads, untested).
- On-phone RTF / latency / RAM.
- Arms A and B have no export path (A's `HybridRNNTCTC` was never exported; not in scope unless A is selected).
