# Architecture redesign — parameter budget (exact counts, 2026-12-14)

Counts from the instantiated PyTorch model (`Zipformer2Transducer`, preset `zf2_c17`), not estimates.
Target from the brief: ≤ 20 MB INT8 on the phone, ~16–17 M parameters.

## 1. Totals
| Vocab | Total (training) | CTC head (not shipped) | **On device** (encoder + predictor + joiner) |
|---|---|---|---|
| 101 (codepoint, arm C1) | 16,250,525 | 22,725 | 16,227,800 |
| **1024 (BPE, arm C2)** | **16,931,699** | 230,400 | **16,701,299** |
| 1536 | 17,309,555 | 345,600 | 16,963,955 |

## 2. Breakdown, V = 1024
| Component | Params | Notes |
|---|---|---|
| Conv2dSubsampling | 611,953 | conv 39,408 · ConvNeXt 105,216 · out Linear 467,136 · norm 193 |
| Stack 0 (ds 1, d192, 2 layers, ff 448) | 1,971,138 | |
| Stack 1 (ds 2, d224, 2 layers, ff 576) | 2,772,916 | per layer: FF1 194,192 · FF2 258,848 · FF3 323,504 · NonlinAttention 151,256 · attention weights 61,968 · 2 × self-attn 21,776 · 2 × conv module 176,064 · norm/bypass ~900 |
| Stack 2 (ds 4, d224, ff 640) | 2,895,158 | |
| Stack 3 (ds 8, d224, ff 640, 8 heads) | 3,105,306 | |
| Stack 4 (ds 4, d224, ff 576) | 2,722,742 | |
| Stack 5 (ds 2, d192, ff 448) | 1,971,332 | |
| Encoder total | 16,050,547 | incl. embed; 2,560 of these are the unused `layers.N.bypass_scale` of the reference |
| Predictor (Embedding 1024×256 + grouped conv) | 264,192 | |
| Joiner (enc proj 224→256, dec proj 256→256, out 256→1024) | 386,560 | |
| CTC head (224→1024) | 230,400 | training only |

Feed-forward modules dominate (~60 % of the encoder). Vocabulary-dependent parameters at V=1024: 0.86 M (5 %).

## 3. Measured exported size (random init with distinct weights; `experiments/arch_redesign/export_random_v1024/report.json`)
| File | fp32 | INT8 (dynamic, MatMul [+Gather for decoder]) |
|---|---|---|
| encoder (+ encoder_proj, CMVN) | 62.91 MiB | **19.09 MiB** |
| decoder (+ decoder_proj) | 1.26 MiB | 0.33 MiB |
| joiner | 1.00 MiB | 0.26 MiB |
| **Total** | 65.17 MiB | **19.67 MiB (20.63 MB decimal)** |

Inside the INT8 encoder: 14.76 MiB int8 MatMul weights, 1.26 MiB fp32 Conv weights (subsampling + depthwise
convs), 0.88 MiB fp32 sliced tables, 0.24 MiB biases, the rest graph/constants. **Margin vs "≤ 20 MB" is thin**
(fits in MiB, 3 % over in decimal MB). Options (measure accuracy on a trained model before choosing):
quantize Conv too (≈ −1 MiB), or a smaller preset (table below).

## 4. Alternatives evaluated (total params at V = 101 / 1024 / 1536)
| Name | dims | layers | ff | Params (M) |
|---|---|---|---|---|
| icefall-small-like | 192,256,256,256,256,192 | 2×6 | 512,768,768,768,768,512 | 20.82 / 21.65 / 22.11 |
| a: smaller ff | same | 2×6 | 384,576,768,768,576,384 | – / 19.88 / 20.34 |
| f: 9 layers | same | 1,2,2,2,1,1 | 512,768,… | 16.78 / 17.61 / 18.07 |
| h: 10 layers | same | 1,2,2,2,2,1 | 384,640,…,384 | 16.83 / 17.66 / 18.12 |
| g: d224, 12 layers, ff 640 | 192,224,224,224,224,192 | 2×6 | 448,640,640,640,640,448 | 16.66 / 17.46 / 17.90 |
| **zf2_c17 (chosen)** | 192,224,224,224,224,192 | 2×6 | 448,576,640,640,576,448 | **16.25 / 16.93 / 17.31** (dec/joiner 256) |
| smaller fallback | same | 2×6 | 384,576,640,640,576,384 | 15.96 / 16.64 / 17.01 |

Chosen: keeps all 12 layers (depth) and the full 6-stack U-Net shape, trims width/FF to meet the budget.

## 5. Comparison arms (same counting)
| Arm | Model | Params | Size note |
|---|---|---|---|
| A | Conformer `h_v2_4x` (V3) | 19,634,378 (encoder 18,536,960; CTC 25,957; unused RNN-T head 1,071,461) | INT8 not exported (no export path exists for it) |
| B | DS-CNN + GRU `base` | 908,133 | the existing GRU presets are 0.3–0.9 M; no size-matched GRU preset exists and existing configs are not modified — B is a small-model reference, not a size-matched arm |
| C1 / C2 | Zipformer2 `zf2_c17` | 16,250,525 / 16,931,699 | as above |
