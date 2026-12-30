# 60db streaming speech recognition architecture

**Repository snapshot · 23 December 2026**  
**Baseline** — Windows microphone application, hash-checked V5 average, greedy transducer. **Experimental** — streaming beam, E06 endpoint revision and E07 bounded convolution. **Planned** — qualified mobile packages, hosted service and expansion to 22 Indian languages.

This is an implementation guide for automatic speech recognition (ASR), also called speech-to-text (STT). Start with [the runtime](#1-system-boundary), [the model](#3-acoustic-model), [streaming state](#5-streaming-protocol), [training](#7-training-and-checkpoint-lineage) or [the source index](#13-source-index). Paths are relative to the repository root. The serialized preset and the loader take precedence over a matching-looking configuration name.

## 1. System boundary

In the tables, Hz means samples or positions per second, kHz means thousands of Hz, ms means milliseconds and a percentage point is an absolute difference between rates. A tensor shape lists its axes in the order exposed by the code. A logit is an unnormalized score. A prefix is the sequence emitted so far.

The product goal is accurate transcription of Indian English, Hindi and natural Hindi–English switching (Hinglish) on modest hardware. Accuracy on ordinary speech, naturally fast speech and speech with interference matters separately. The current implementation shares an acoustic encoder, alphabet and decoder across languages. The microphone user does not choose a language. There is no separate language identification decision, translation stage or word timing head in this path.

A central processing unit (CPU) runs the default path. Graphics processing unit (GPU) experiments use NVIDIA CUDA. The project uses “production baseline” to identify the weights against which changes are judged. The repository demonstrates a working local application. Server availability, release certification, mobile readiness and a guaranteed latency service level are **Not verified**. The 10–15 MB package goal in `CLAUDE_CODE_STT_BUILD_SPEC.md` is aspirational. The current checkpoint alone is 65,245,251 bytes (62.22 binary mebibytes, MiB). Accuracy takes priority over shrinking the model.

### End-to-end flow

```mermaid
flowchart TD
  Mic[Microphone] --> CB[sounddevice callback and Inbox]
  CB --> Capture[Capture worker with ordered frame offsets]
  Capture --> Save[Local float WAV and session reports]
  Capture --> Mono[Mean over channels and stateful resampling]
  Mono --> Buffer[16 kHz mono float buffer]
  File[File replay] --> Mono
  PCM[Packed training or evaluation PCM] --> Wave[Float waveform and true lengths]
  Buffer --> Frame[Complete windows and log Mel features]
  Wave --> Frame
  Frame --> Norm[Fixed global normalization]
  Norm --> Sub[Conv2d and ConvNeXt embedding]
  Sub --> Enc[Six Zipformer2 stacks and output downsample]
  Enc --> Acoustic[224 features per output frame]
  Acoustic --> Join[Transducer joiner]
  Prefix[Recent output tokens] --> Predictor[Grouped convolution predictor]
  Predictor --> Join
  Join --> Greedy[Live greedy search]
  Join -. experimental .-> Beam[Width four search]
  Greedy --> IDs[Token history]
  Beam --> IDs
  IDs --> Prefix
  IDs --> Text[Codepoint decoding]
  Text --> UI[Partial and final text]
  Acoustic --> CTC[Auxiliary CTC projection]
  CTC --> Diagnostic[Training loss or diagnostic decode]
```

`Test-Microphone.cmd` changes to the checkout and runs `scripts/live_v5.py` with `--backend cpu` using the local GPU-capable Python environment. The Tkinter graphical user interface (GUI) sets two PyTorch CPU threads, loads the chosen backend in a worker and starts `capture` in `src/streaming/live_v5.py`. The GUI receives status, partial and final messages. Loading the model does not start training. All diagrams show alternative branches explicitly. The auxiliary head does not contribute scores to live greedy recognition.

## 2. Audio and features

### Acquisition contract

| Operation | Implemented behavior | Source |
|---|---|---|
| Microphone | Device default sample rate, up to two input channels, float32, host-selected block length (`blocksize=0`) | `src/streaming/live_v5.py`, `capture` |
| Packet validation | `Session` accepts 8,000–192,000 Hz and 1–32 channels. Input must be ordered, finite, float32, two-dimensional and at most two seconds per call. | `Session.feed` |
| Buffering | Callback copies input to a queue with 128 slots. Processing runs outside the callback. Reject device status errors, queue overflow and inconsistent frame counts. | `Inbox`, `capture` |
| Channel conversion | Arithmetic mean over channels in float32. No microphone selection by signal level. | `Session.feed` |
| Resampling | Keep 16 kHz unchanged. Otherwise use a persistent single-channel soxr high-quality stream and drain at end. | `Session.__init__`, `Session.finish` |
| File path | `decode_audio` uses soundfile and mono conversion with resampling when needed. The session replay path instead feeds stored device-rate blocks through `Session`. | `src/audio/features.py`, `src/streaming/live_v5.py` |
| Packed data | Little-endian signed 16-bit pulse-code modulation (PCM), scaled by 1/32768. Index offsets and lengths count samples. | `src/data/packed.py`, `PackedAudio.wav` |
| Evaluation packets | 320 samples at 16 kHz = 20 ms. A final packet may be short. | `scripts/e05_parallel.py`, `scripts/e07_eval.py` |

The 20 ms interface is a replay convention. Hardware callbacks can deliver different block sizes. `Session.finish` rejects an empty capture or a resampled count differing by more than one sample from the expected count. The input loop fails if the microphone becomes inactive or no data arrives for over three seconds. Silence is valid audio and passes through the model. Stop or a configured duration ends capture. No automatic silence endpoint, acoustic echo cancellation, denoiser or automatic gain controller appears in the verified live path.

**Local data handling.** By default the capture worker writes the original device-channel floating-point WAV under `LOCALAPPDATA/V5Private` with a generated name, then writes metrics and parity JSON alongside it. Replay checks input format and uses a different block size (997 frames). This persists voice data even though inference is local. Retention policy and encryption at rest are **Not verified**.

### Feature contract

`src/audio/features.py` defines `LogMel` and `mel_filterbank`. `src/data/packed.py` defines the equivalent length calculation. For a waveform of N samples, the number of complete feature frames is

`F = max(0, 1 + floor((N − 400) / 160))`.

1. Unfold 400-sample (25 ms) windows with a 160-sample (10 ms) hop. There is no centering. Fewer than 400 samples yield zero frames.
2. Multiply by a periodic Hann window. Compute a 512-point real fast Fourier transform (FFT) and squared magnitude. There are 257 nonnegative frequency bins. FFT zero extension does not lengthen the recording.
3. Multiply by the triangular Mel filter bank spanning 20 Hz through 8 kHz with 80 output bands. Take the natural logarithm of energy plus `1e-6`. Output is `[B,F,80]`, where B is the batch size.
4. Apply global cepstral mean and variance normalization (CMVN) to the log-Mel features. `Zipformer2Transducer._norm` computes `(features − cmvn_mean) / cmvn_std` independently for each band. The checkpoint carries two length-80 buffers. Observed mean range −8.7476 to −0.6257, standard deviation range 3.7464 to 5.5049. `set_cmvn` floors newly installed standard deviations at `1e-5`. `estimate_cmvn` can estimate statistics from training clips. The exact historical sample used for the loaded buffers is **Not verified**.

Batch collators right-pad waveforms for tensor storage and keep real lengths. Training uses those lengths to form encoder masks and losses. The evaluation path in `Zipformer2Transducer.encode` groups by length and crops to the real time extent before dense encoding where applicable. Adding batch padding does not slow speech down. Explicit time perturbation is a separate operation.

## 3. Acoustic model

### Identity and parameter accounting

`src/streaming/live_v5.py::load` checks both file hashes, embedded tokenizer equality, the inference-only flag, vocabulary size and parameter total. It constructs `Zipformer2Transducer` from the saved preset, strictly loads the state dictionary, sets evaluation mode and transfers it to the selected device. The implementation lives under `src/models/zipformer2/`. Older Conformer, recurrent and hybrid classes remain in the tree, outside this load path.

| Component | Parameters | Output |
|---|---:|---|
| Encoder embedding | 611,953 | 192 channels at about 50 Hz |
| Zipformer2 encoder | 15,438,594 | 224 channels at about 25 Hz |
| Connectionist temporal classification (CTC) head | 22,725 | 101 logits per acoustic frame |
| Stateless prediction network | 34,048 | 256 channels per history |
| Joiner | 149,349 | 101 logits per frame and history |
| **Total** | **16,256,669** | One shared multilingual model |

Counts come from `num_params` and `param_breakdown` on the averaged model. All 16,256,669 parameter elements have the gradient flag set on construction/loading. Inference performs zero weight updates. Evaluation mode and disabling gradient recording serve different purposes. Fine-tuning scripts can freeze subsets explicitly.

```mermaid
flowchart LR
  F[80 log Mel bands] --> N[Global CMVN]
  N --> E[Three spatial convolutions and ConvNeXt]
  E --> P[2432 to 192 and BiasNorm]
  P --> S1[Stack 1 width 192 rate 1]
  S1 --> S2[Stack 2 width 224 divisor 2]
  S2 --> S3[Stack 3 width 224 divisor 4]
  S3 --> S4[Stack 4 width 224 divisor 8]
  S4 --> S5[Stack 5 width 224 divisor 4]
  S5 --> S6[Stack 6 width 192 divisor 2]
  S5 -->|last 32 channels| Merge[224 channel merge]
  S6 -->|192 channels| Merge
  Merge --> Down[Learned pair downsampling]
  Down --> H[CTC linear head]
  Down --> J[Encoder projection]
  Y[8 token history] --> D[Embedding and grouped Conv1d]
  D --> DP[Decoder projection]
  DP --> Add[Sum and tanh]
  J --> Add
  Add --> V[101 transducer logits]
```

### 3.1 Subsampling and embedding

`src/models/zipformer2/subsampling.py::Conv2dSubsampling` inserts a channel axis. The spatial axes are time then Mel frequency. Below, `G = floor((F−7)/2)` for valid inputs. Live inference handles shorter inputs before calling the convolutions.

| Stage | Kernel / stride / padding in time × frequency | Output shape | Transformation |
|---|---|---|---|
| Input | — | B × 1 × F × 80 | Normalized features |
| Conv2d 1 | 3×3 / 1×1 / 0×1 | B × 8 × (F−2) × 80 | ScaleGrad, Balancer, SwooshR |
| Conv2d 2 | 3×3 / 2×2 / 0×0 | B × 32 × floor((F−3)/2) × 39 | Balancer, SwooshR |
| Conv2d 3 | 3×3 / 1×2 / 0×0 | B × 128 × G × 19 | Balancer, SwooshR |
| ConvNeXt residual | Depthwise 7×7 / 1×1 / 3×3 offline | B × 128 × G × 19 | 128 groups, pointwise 128→384, Balancer, SwooshL, pointwise 384→128, add bypass |
| Flatten and project | Per frame | B × G × 192 | Flatten 128×19 = 2,432, linear to 192, BiasNorm, scheduled dropout in training |

SwooshL and SwooshR are the repository's smooth nonlinearities in `src/models/zipformer2/scaling.py`. ScaleGrad, Balancer and Whiten affect training gradients. BiasNorm uses a learned bias to compute the normalization scale. The ConvNeXt layer needs three embedding positions of history and three of right context. A regular streaming call supplies 19 pre-ConvNeXt positions, returns 16 positions and retains a three-position left cache. End-of-stream treatment is described in section 5.

### 3.2 Encoder stacks in execution order

The following table is the averaged checkpoint preset, expanded to the actual sublayers. Each row contains **two encoder layers**. Each of a stack’s two layers uses the same dimensions but owns independent weights. The time-major shape between stacks is `[G,B,D]`. Each divisor d is relative to the 50 Hz input. The stack processes `ceil(G/d)` positions internally and restores G positions before passing to the next stack. Divisors do not multiply across stacks.

| Stack / layers | Input → working channels D | d | Internal Hz | Center / cached positions | Heads | Three feed-forward inner widths | Depthwise kernel |
|---|---|---:|---:|---|---:|---|---:|
| 1 / 1–2 | 192→192 | 1 | 50 | 16 / 128 | 4 | 336, 448, 560 | 31 |
| 2 / 3–4 | 192→224 | 2 | 25 | 8 / 64 | 4 | 432, 576, 720 | 31 |
| 3 / 5–6 | 224→224 | 4 | 12.5 | 4 / 32 | 4 | 480, 640, 800 | 15 |
| 4 / 7–8 | 224→224 | 8 | 6.25 | 2 / 16 | 8 | 480, 640, 800 | 15 |
| 5 / 9–10 | 224→224 | 4 | 12.5 | 4 / 32 | 4 | 432, 576, 720 | 15 |
| 6 / 11–12 | 224→192 | 2 | 25 | 8 / 64 | 4 | 336, 448, 560 | 31 |

- `src/models/zipformer2/scaling.py::convert_num_channels` truncates trailing channels or appends zeros. All six stacks use unmasked width 192 for training feature masks.
- `src/models/zipformer2/zipformer.py::SimpleDownsample` forms a learned softmax-weighted sum of d adjacent frames. An incomplete group repeats the last frame in eager execution. `DownsampledZipformer2Encoder` upsamples, crops to the original length and combines the result with the pre-downsample bypass.
- `Zipformer2._get_full_dim_output` takes the final stack's 192 channels and fills channels 192–223 from stack 5. The final factor-two downsample gives `T = max(0, floor((G+1)/2))`. Output is batch-major `[B,T,224]`. A complete 16-position center produces eight acoustic frames.
- Combining neighboring features reduces temporal detail and compute. It does not imply that a word or token must occupy 40 ms. The transducer may emit multiple tokens per frame.

### 3.3 Inside one encoder layer

The execution order in `Zipformer2EncoderLayer.streaming_forward` matters for reproduction. Compute relative-position attention weights from the layer input first. Add feed-forward 1, nonlinear attention, self-attention 1, convolution 1 and feed-forward 2 as residual updates. Apply the middle bypass from the original input. Add self-attention 2, convolution 2 and feed-forward 3, apply BiasNorm, then the final learned bypass. Each feed-forward module maps D to its table width and back through a fused SwooshL, dropout and projection. Scheduled training regularizers and layer skipping are disabled for evaluation.

**Attention.** `RelPositionMultiheadAttentionWeights` projects each head to 32 query, 32 key and four positional-query channels. The combined width is 272 for four heads or 544 for eight. A 48-dimensional relative positional embedding is projected to the positional head dimensions. Content dot products and relative-position scores are added, unavailable keys are masked, and softmax normalizes across keys. The two `SelfAttention` branches reuse these weights with separate 12-channel values per head. `NonlinAttention` uses the first head's weights on gated features with width 3D/4. These operations preserve the working shape.

**Visibility.** The offline causal mask in `Zipformer2._get_attn_mask` allows the current chunk and up to eight previous chunks. Every position can see its entire current chunk. Earlier and later chunks outside this range are masked. Streaming implements the same limit with history tensors and a padding mask. This is chunk-causal, not sample-causal. The 2.56 s cache is a direct attention window. Stacked layers can carry older information indirectly.

**Convolution.** `ConvolutionModule` maps D→2D, splits the channels and applies a sigmoid gate. It masks padding and passes channel-first features to `src/models/zipformer2/scaling.py::ChunkCausalDepthwiseConv1d`. For kernel K, let r = floor(K/2). Two stride-one filters with D groups operate in parallel.

- The causal filter has width r+1 (16 or 8) and uses r cached inputs on the left.
- The chunkwise filter has width K (31 or 15), symmetric padding r, and in V5 sees only the current block. Each position is multiplied by `1 + left_edge + right_edge`. Learned edge vectors are cropped when the block is short or separated by zeros when it is wide. The scaled output is added to the causal output.
- SwooshR and projection restore D channels before residual addition. Both convolution modules have independent caches and parameters.

In unrestricted processing the entire sequence can act as one convolution block. This simultaneously changes which neighbors are available and where scaling is applied. That distinction motivates E07.

## 4. Text and recognition heads

### Vocabulary and references

`tokenizers/cp_test4_v1.json` is a 101-entry Unicode codepoint vocabulary. `src/text/tokenizer.py::split_units` uses `list(text)` in this mode. A combining vowel sign or virama can occupy its own token. The tokenizer does not infer words, translate Hindi or insert punctuation.

| IDs | Meaning |
|---|---|
| 0 | Shared blank, removed during detokenization |
| 1 | Unknown codepoint, decoded literally as `<unk>` |
| 2 | Literal space, the explicit word separator |
| 3 | ASCII apostrophe |
| 4–13 | ASCII digits 0–9 |
| 14–39 | Lowercase Latin a–z |
| 40–100 | Selected Devanagari letters and marks, including nukta at 87 and virama at 100 |

Verified round trips with `src/text/v5_p250.py::encode` and the loaded tokenizer follow.

| Text | IDs |
|---|---|
| hello india | 21 18 25 25 28 2 22 27 17 22 14 |
| नमस्ते भारत | 73 78 85 100 69 95 2 77 88 80 69 |
| आज meeting है | 44 61 2 26 18 18 33 22 27 20 2 86 96 |

`Tokenizer.encode` looks up units directly. Case conversion and punctuation removal are not implicit. Unsupported symbols map to ID 1. `Tokenizer.decode` concatenates nonblank entries without merging repeated tokens. The pilot adapter can represent U+0931 as U+0930 followed by U+093C (80, 87) and apply Unicode Normalization Form C (NFC) on adapter decode. `Session.text` calls the base tokenizer directly. Do not silently add the adapter's normalization to live output or strict scoring.

The token artifact's normalization metadata says `tn-v1`. The continuation target policy is separate. `scripts/v5_r1_data.py::target` verifies `text == text_orig` and recomputes `text_norm` from the original using `scripts/m2_cleanup_proposal.py::text_norm`. That function applies NFC, whitespace splitting/rejoining, a Latin word map and specific Devanagari mark rules, including nukta and chandrabindu handling. `NormalizedView` supplies this derived string to the collator in memory. E05 uses its verified original text field. Evaluation protocols must identify whether they use supplied or normalized references. Whisper output is not a reference or training label in the paths described here.

### Transducer and CTC

RNN-T means recurrent neural network transducer. V5 uses the transducer objective with a **stateless** prediction network rather than a recurrent hidden state. Let h be the encoder vector at time t and g the prediction vector for a token prefix of length u.

- `src/models/zipformer2/decoder.py::Decoder` embeds each ID into 256 channels. A grouped one-dimensional convolution (256→256, 64 groups, kernel 8, stride 1, no bias) and rectified linear activation produce the prediction vector. Each group sees four input channels. Training left-pads histories. Inference provides exactly eight IDs. Negative padding IDs are explicitly zeroed after lookup.
- `src/models/zipformer2/joiner.py::Joiner` and `src/models/zipformer2/asr_model.py::joint_logits` compute `z(t,u) = Wout tanh(Wenc h(t) + Wdec g(u))`, with biases in the linear layers. Encoder 224→256, predictor 256→256, output 256→101. Softmax over 101 logits gives the next transition distribution. For training, broadcasting gives `[B,T,U+1,101]`, where U is the padded target length.
- Blank advances acoustic time without adding a token. A label advances the prefix, permitting another decision at the same acoustic frame. Training sums the probabilities of admissible alignments. The search-time cap of five emissions is not a CTC feasibility rule.
- `ctc_out` applies dropout probability 0.1 in training and a 224→101 linear projection at each acoustic frame. In this branch a frame provides at most one label. CTC sums over frame-level paths that collapse to the target. `src/decoding/ctc.py::greedy_ids` selects frame maxima, collapses adjacent repeats and removes blanks. A blank between two equal labels preserves both. The CTC head is auxiliary during training and available independently for diagnostics.

## 5. Streaming protocol

### State and ownership

Create one `V5Stream` per utterance with an evaluation-mode model. `src/streaming/v5_r1.py` requires `stream_chunk_frames() == (45,32)`. Frontend and decoder state belong to the stream. Reuse weights across utterances and allocate a new stream to reset all histories. Pushing after finalization raises an error. Direct `push` requires a mono floating tensor. The higher-level session is responsible for input order and rate conversion.

```mermaid
flowchart TD
  P[Append mono samples] --> Enough{At least 7440?}
  Enough -->|yes| F[LogMel over first 7440]
  F --> E[45 features to 16 center positions]
  E --> C[Attention and convolution with caches]
  C --> R[8 acoustic frames to search]
  R --> Step[Advance 5120 samples and update state]
  Step --> Enough
  Enough -->|no| End{Final requested?}
  End -->|no| Return[Return newly emitted IDs and retain tail]
  Return --> P
  End -->|yes| Tail[Extract complete feature windows only]
  Tail --> Valid{Any valid embedding positions?}
  Valid -->|yes| Flush[Pad ConvNeXt context and encode actual tail blocks]
  Flush --> Check[Verify expected output frame count]
  Valid -->|no| Check
  Check --> Done[Close stream and return final text through Session]
```

`Zipformer2.get_init_states` creates six zero-filled tensors per layer. With d from the stack table, L = 128/d, H heads, D channels, and r the convolution radius, the shapes are as follows.

| State per layer | Shape | Update |
|---|---|---|
| Attention key | [L,B,32H] | Append current keys, keep last L |
| Nonlinear attention input | [1,B,L,3D/4] | Append gated inputs along time |
| Value 1 and value 2 | Two × [L,B,12H] | Independent projected histories |
| Convolution 1 and 2 | Two × [B,D,r] | Last r inputs to each causal filter |

Twelve layers give 72 tensors. `init_stream_state` appends the ConvNeXt cache `[B,128,3,19]` and an integer processed-position count `[B]`, making 74. For layer 1 and one stream, key shape is [128,1,128], nonlinear state [1,1,128,144], values [128,1,48] each, and convolution states [1,192,15] each. Unfilled history slots are masked using the processed count. The greedy decoder separately holds an eight-ID context, the cached projected prediction and accumulated hypotheses. Audio buffering, elapsed samples and emitted frame counts are separate from these neural caches.

### Timing example at 16 kHz

| Quantity | Calculation | Result |
|---|---|---|
| First regular feature block | 44 hops × 160 + 400 | 7,440 samples = 465 ms |
| Advance | 32 hops × 160 | 5,120 samples = 320 ms |
| Retained overlap at exact threshold | 7,440 − 5,120 | 2,320 samples = 145 ms |
| Extra feature positions | 45 − 32 | 13 hops = 130 ms |
| Input to stack 1 | (45 − 7) / 2 − 3 | 16 positions |
| Output | 16 / 2 | 8 positions at nominal 40 ms spacing |
| Previous attention context | 128 × 20 ms | 2,560 ms |

The 130 ms feature-horizon figure excludes the 15 ms difference between a 25 ms analysis window and a 10 ms hop. The 145 ms waveform overlap includes it. Neither number predicts when a nonblank token will appear.

With 320-sample packets, packet 23 ends at 460 ms with 7,360 samples. Packet 24 reaches 7,680 samples at 480 ms. The model processes exactly 7,440 and retains 2,560, including 240 samples beyond the first window. Sixteen more packets reach the next trigger at 800 ms. Its exact threshold was 785 ms. The next trigger arrives at 1,120 ms. Log-Mel and embedding computations overlap at the edges. Attention, convolution and predictor histories are reused. Previously emitted acoustic centers are not decoded twice.

### Tail handling

`V5Stream._finish` recomputes the number of complete windows in the residual buffer and obtains `max(0,floor((F−7)/2))` valid positions. Fewer than nine feature frames cannot yield an embedding. The minimum for one is 1,680 samples. The code pads the right **embedding context** of ConvNeXt with zeros, never the waveform to a fabricated full chunk. It splits remaining positions into blocks of up to 16. The last partial block uses the nominal scaling grid if earlier blocks exist. A single short utterance uses its own width. Only `ceil(block_length/2)` outputs enter decoding. A frame-count assertion checks the entire utterance against `output_lengths` before closure.

## 6. Decoding and inference modes

```mermaid
flowchart TD
  X[Encoder frames] --> Mode{Recognition path}
  Mode -->|CTC diagnostic| C[Per-frame projection and argmax]
  C --> Collapse[Collapse repeats then remove blanks]
  Mode -->|Live| G[Greedy prefix and projected predictor]
  G --> Score[Join frame and prefix]
  Score --> Choice{Blank or emission cap?}
  Choice -->|no| Emit[Append token and update last eight IDs]
  Emit --> Score
  Choice -->|yes| Next[Next frame]
  Next --> G
  Mode -->|Experimental| Beam[Expand four active paths in log space]
  Beam --> Merge[Merge identical prefixes and prune]
  Merge --> Beam
  Merge --> Best[Best surviving prefix]
  Best --> Text[Decode IDs]
  Collapse --> Text
  Emit --> Text
```

**Live greedy.** `init_decoder_state` starts with seven −1 padding positions and a final blank 0. `_greedy_frames` projects the encoder once, adds the cached predictor projection, applies tanh and the output layer, and takes the maximum logit. Only emitting streams update context and predictor. Blank stops work for that frame. After five emitted labels the loop advances even without a subsequent blank. `V5Stream.push` returns new IDs. `Session.text` decodes the entire accumulated history for display.

**Experimental streaming beam.** `scripts/e03_stream_beam.py::BeamState` stores log probabilities keyed by full padded token tuples. It starts at log probability zero. For each frame it caches prediction projections by the last eight IDs, computes log-softmax, adds the parent path score and sends blank continuations to a completed set. Identical histories merge by log-add-exp. At each depth it selects the best four nonblank extensions globally. At depth five extensions enter the completed set. The search can stop early when four completed paths exist and the best extension trails the fourth by more than five log-score units. It retains four completed paths per frame. The predictor cache is cleared above 2,048 entries at the start of an advance call. `BeamStream.push` returns the entire revisable best prefix with the initial context stripped. A client must replace its partial display rather than append it. This CPU path has no external language model or insertion bonus. `src/decoding/rnnt_beam.py::modified_beam_search` is a separate implementation with optional language-model arguments.

**Offline has two meanings in this repository.** Feeding the entire waveform to `LogMel` and `model.encode` with the saved chunk mask is an offline implementation of the streaming geometry. It is a parity reference. Setting encoder chunk size to −1 permits unrestricted context and changes recognition behavior. E06 deliberately uses the latter as a diagnostic. A CTC argmax, a greedy transducer and a beam transducer need not agree on identical encoder vectors.

## 7. Training and checkpoint lineage

### Which recipe produced the loaded model?

| Stage | Evidence and scope |
|---|---|
| Historical V4 | `configs/v4_full.yaml` and `src/training/train_arch.py` describe the weighted `v4_full_w4` run, seeded at 20261216, warm-started from update 4,000, maximum update 36,200, maximum clip length 20 s. The config sets 72 padded seconds per microbatch, accumulation four, log every 50, save every 250, evaluate and keep every 2,500 updates. The configuration's five-pass description refers to this weighted schedule. |
| V5 initialization | `src/training/v5_r1.py::initialize` checks the historical full checkpoint and `experiments/v5/init/u036200_ctx8.ckpt`. The predictor convolution grows from two to eight taps with six leading zero taps. The two existing taps and other weights are verified. |
| Qualification | `configs/v5_r1_qualification.yaml` caps the single-device check at one successful update. `configs/model2_v5_q2.yaml` caps the device comparison at two updates per arm. Neither specifies the full pilot length. |
| V5 pilot | `kaggle/v5_p250_kernel.py` launches two ranks of `scripts/v5_p250_device.py`. Exactly 250 updates use the pilot plan. The final training checkpoint is `reports/model2_v5_pilot250/kaggle/model2_v5_p250_u036450.ckpt`. |
| Inference average | `reports/model2_v5_averaged_qualification/preserve.py` checks the two sources, interpolates each named parameter with CPU `torch.lerp(base,pilot,0.5)` and keeps equal buffers. The result contains model, metadata and tokenizer only. |

The live model is a fixed interpolation of two specified weight sets. Its file is `reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt`. The loader pins SHA-256 `bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a` and tokenizer SHA-256 `31b9e2af4b8429e2aaa4bc59a144ac6c1c9064f2bf6b87e936877372aab338c7`.

```mermaid
flowchart TD
  M[Original manifests and PCM packs] --> Filter[Integrity checks and target policy]
  Filter --> Plan[Seeded language pools and ordered pilot plan]
  Plan --> Batch[Four global microbatches across two ranks]
  Batch --> Waves[Pad waveforms and retain lengths]
  Batch --> Targets[Tokenize targets and retain lengths]
  Waves --> Model[Log Mel and trainable encoder]
  Model --> RN[Transducer logits and alignment loss]
  Targets --> RN
  Model --> Feasible{CTC feasible?}
  Targets --> Feasible
  Feasible -->|yes| CT[CTC loss on valid rows]
  Feasible -->|no| Only[Keep row in transducer loss]
  RN --> Loss[Transducer loss plus 0.3 CTC]
  CT --> Loss
  Only --> Loss
  Loss --> Back[Scaled backward and summed gradients]
  Back --> Step[ScaledAdam update with Eden schedule]
  Step --> Save[Checkpoint and restore checks]
  Save --> Pilot[Pilot update 36450]
  Base[Context eight update 36200] --> Model
  Base --> Avg[Equal parameter average]
  Pilot --> Avg
  Avg --> Eval[Separate qualification and inference]
```

### One pilot update

1. `scripts/v5_p250_preflight.py` builds three shuffled pools from eligible 88,000–96,000 sample clips (5.5–6.0 s), using seed 36200. It interleaves Hindi, mixed and English for 4,000 rounds. The pilot traverses the resulting 12,000 unique IDs in order once. The historical trainer uses `duration_batches` in `src/data/packed.py` to sort by sample length and cap longest duration times count before shuffling batches. `bucket_batches` is another utility. Neither rearranges the fixed pilot order.
2. Update j consumes 48 examples. Rank 0 processes global microbatches 0 and 2, rank 1 handles 1 and 3. Each contains 12 clips. The seed is `36200 + 4j + micro`. Each block must satisfy `12 × max(samples) ≤ 72 × 16000`.
3. `collate` returns zero-padded float waveforms, sample lengths, concatenated target IDs, target lengths and metadata. `feature_lengths` excludes incomplete windows. Run LogMel and the encoder, preserve true output lengths and compute prediction states from a leading blank and the target histories. The pilot checks its per-row CTC mask against the plan.
4. `src/training/v5_r1.py::losses` uses all valid nonempty targets for RNN-T. Let U be target length and R the number of adjacent equal token pairs. CTC requires `T ≥ U + R` because consecutive identical labels need separating blanks. Use only feasible rows for CTC. Reject IDs below 2 in targets, empty targets and nonpositive output lengths.
5. Sum transducer losses and divide by the sum of target lengths. Separately sum CTC losses and divide by the sum of feasible target lengths, using zero if none qualify. The microbatch loss is `Lrnnt + 0.3 × Lctc`. This continuation code is authoritative for masking. The generic `Zipformer2Transducer.loss` instead passes all rows to CTC with `zero_infinity=True` and divides by all target tokens. Its numerical weighting can differ when an alignment is infeasible.
6. CUDA automatic mixed precision (AMP) uses autocasting and a restored gradient scaler. The joiner's final linear projection is explicitly float32 in `joint_logits`. Each rank backpropagates scaled loss divided by four. `train_arch._sync_grads` sums gradients across ranks. The pilot unscales, tests finiteness, verifies gradient identity and checks that the new predictor taps receive gradients.
7. `commit` advances the schedule using completed updates and actual unpadded hours, steps the optimizer through the scaler, clears gradients and credits progress only on success. The generic helper can return failure after a scale decrease. The pilot asserts successful finite updates. It does not silently treat overflow as progress.

### Optimizer, regularization and persistence

`src/models/zipformer2/optim.py` implements ScaledAdam and Eden. ScaledAdam uses parameter-scale-aware updates, betas (0.9, 0.98) and adaptive clipping scale 2.0. The scale is not a fixed global norm threshold of 2. Migration preserves optimizer and scheduler progress. New predictor taps get zero update momentum and variance initialized from the prior pair's mean. Parameter root-mean-square (RMS) state is recomputed.

The restored Eden schedule uses base rate 0.045, 7,500 updates, 3.5 schedule epochs of 464 exposure hours and 500 warmup batches. In the pilot, warmup is already complete. The checked expression is

`lr = 0.045 × (1 + (update/7500)²)^(−1/4) × (1 + (hours_seen/1624)²)^(−1/4)`.

The device qualification config gives a starting rate of about 0.014509. The optimizer's internal step counter and the run update counter are distinct. The pilot calls `set_batch_count(update × 5)`. Scheduled dropout goes from 0.3 to 0.1 across 20,000 adjusted batches. `Zipformer2.get_feature_masks` uses a 0.125 feature-mask dropout probability with shared masks across stacks during training. The V4 config leaves optional speed, channel and spectrogram augmentation disabled. The pilot loop does not mix environmental noise.

`save` writes a new file exclusively and includes model, optimizer, schedule, scaler, progress and random states for PyTorch CPU/GPU and Python. The pilot additionally gathers adaptive state by rank, saves after updates 125 and 250 of the pilot and verifies restoration, including hashes and cursor. The pilot is fixed-length. Its final training artifact is distinct from the minimal averaged inference artifact. Automatic validation-based early stopping in that script is **Not verified**. Held-out scoring is separate. The inference average lacks optimizer and scheduler state and cannot resume the historical optimizer trajectory.

**Later experiments.** `scripts/e05_train.py` starts from the average, freezes all but the last two encoder stacks, predictor and joiner (4,877,471 parameters), replaces Balancer and Whiten in its experimental copy, and uses AdamW with zero weight decay, peak rate 0.00002, 16-step warmup, cosine decay and norm clipping at 1. It runs 256 updates per arm with checks every 64. At selection it permits up to 0.5 points original WER regression and minimizes the sum of original and competing WER against step zero. The stored partial checkpoints need their frozen base and module order. These settings are not the V5 pilot recipe.

## 8. Data architecture and inventory

### Storage and provenance

A JSON Lines manifest gives one record per row. `id` identifies the clip, `source` its corpus, `language` the working label (`en`, `hi` or `hi-en`), and `group` a speaker or recording-group key. Some keys identify shards, so counting groups does not count people. `pcm_set` points to the memory-mapped pack. `offset` and `n` specify the start and length in 16 kHz samples. Optional source paths, original rates, demographics and recording metadata vary by corpus. Some indexes are views into several packs on different local volumes. Moving the repository alone does not move these audio packs.

`raw_text` preserves the source field, `text` is the supplied working transcript, `text_orig` pins the pre-proposal string and `text_norm` is a separate derived target. The current manifest also carries decision fields. `scripts/m2_cleanup_proposal.py` contains source-specific rejection, clipping, reference and leakage rules. Treat proposal code separately from the final decisions in `data/manifests/model2_v5_manual_exclusions.csv` and the pinned filtered manifest. `scripts/v5_pcm_integrity.py` checks mapped sample ranges and digests. `scripts/e05_verify_inputs.py` compares original indexes, identities, offsets, labels, digests and group exclusions for E05.

### Reading a manifest safely

Given an index row, map the named pack read-only, slice `[offset:offset+n]`, and check that the slice contains exactly n samples. Convert to float before scaling. For example, 96,000 samples represent 6 s, independent of the sample offset or batch width. Where recorded, validate the digest against the original integer PCM before any conversion. The E05 verification path compares the packed source's `raw_text`, `text`, `offset` and `n`. A decoder disagreement alone is insufficient evidence to reject or rewrite an original transcript.

Historical filtering rules can vary by source. For example, the cleanup proposal includes a digital-clipping check above 0.1% of samples in its applicable branch, flags misaligned or incomplete transcripts, and tests overlap with evaluation speakers or text. This is not evidence that every source was subjected to an identical rule. The frozen index and explicit exclusions determine the reproducible pool.

### Distinct versions and split sizes

Durations below are sums of `n / 57,600,000` hours per index. These rows overlap or represent different versions. **Do not add them.** The historical pack names below refer to external indexes inspected under the local packed-data root used by `scripts/e03_holdout.py`.

| Inventory | Records | Hours | Interpretation |
|---|---:|---:|---|
| All original raw downloads before preparation | Not verified | Not verified | No single definitive raw inventory established |
| Historical `v4_full` | 195,006 | 337.741 | Earlier unweighted pool |
| Historical `v4_full_w4` | 280,613 | 463.892 | Weighted exposure per pass, including repetitions |
| Current filtered V5 pool | 181,520 | 314.831 | Available rows, not a claim of identical historical exposure |
| V5 continuation pilot | 12,000 | 18.952 | Selected subset, 4,000 rows per language |
| `v1_val` | 1,924 | 3.397 | Historical validation index |
| `v1_cv27_india_dev` | 400 | 0.469 | Indian English diagnostic index |
| `v3_eval_vaani` / `v3_eval_nisp` | 2,232 / 1,256 | 3.002 / 3.071 | Historical evaluation indexes |
| `experiments/v5/v5_dev_vaani.jsonl` | 1,732 | 2.431 | VAANI validation pool, 417 group IDs |
| `reports/E05/reserved.jsonl` | 240 | 0.402 | Previously reserved, now scored, 171 groups |
| `reports/E06/panel.json` | 522 | 0.646 | Training / dev / test, 174 each, 0.21541 / 0.21493 / 0.21541 h |
| `reports/E06/candidates.jsonl` | 353 | 0.477 | Development inventory, no claim of untouched release status |

The active file is `data/manifests/model2_v5_train_manual_filtered.jsonl`, SHA-256 `0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520`. Direct inspection yields 13,660 different group IDs. The earlier 309.16-hour figure does not describe this file. The connection between that number and a specific historical manifest is **Not verified**.

| Working label | Clips | Hours | Under 2 s | At least 3.5 words/s, hours |
|---|---:|---:|---:|---:|
| Indian English | 71,933 | 122.846 | 2,337 | 2.99 |
| Hindi | 72,898 | 124.049 | 2,524 | 10.32 |
| Hinglish | 36,689 | 67.937 | 114 | 4.36 |

The following unweighted clip percentiles come from that same manifest. Rate is whitespace-separated words in `text` divided by total duration including silence. It is not phoneme speed. The 10th, 50th and 90th percentiles are calculated independently in each column.

| Label | Duration in seconds, p10 / median / p90 | Words per second, p10 / median / p90 |
|---|---|---|
| English | 2.800 / 5.496 / 10.469 | 1.412 / 2.044 / 3.054 |
| Hindi | 2.906 / 5.457 / 10.238 | 1.682 / 2.586 / 3.542 |
| Mixed | 3.550 / 6.550 / 10.550 | 1.319 / 1.985 / 3.206 |

Source totals by manifest `source`, rounded independently to hours, include Common Voice India 21 (58.00), India 27 (1.42), Hindi 27 (2.97), NISP English (25.86), NISP Hindi (2.43), NPTEL (25.89), IndicVoices (33.56), Kathbath (39.03), Shrutilipi (31.55), MUCS (52.95), and VAANI English (11.46), Hindi (14.52) and mixed (15.21). MUCS includes 202 English-labeled rows. Its **mixed-only** contribution is about 52.72 h. Source and language are different fields.

`scripts/e06_overlap.py` found nonempty raw references and equality of text and original fields throughout the pinned manifest. All 36,689 mixed entries contain both scripts, as do 57 Hindi entries. This is a script check, not a semantic certification. `scripts/e06_pool.py` compared normalized 128-bin RMS envelopes across 522 diagnostic recordings. Maximum correlation was 0.670, with no pair reaching 0.98. Exact digests catch identical PCM. This envelope screen can miss shifts, edits and re-encodings. Neither check certifies correct words. Natural overlap hours, microphone models, signal-to-noise distribution and the proportion of genuinely quiet original recordings are **Not verified**.

## 9. Evaluation and engineering evidence

### Metrics, panels and leakage

`src/evaluation/metrics.py` implements unit-cost Levenshtein distance. With substitutions S, deletions D, insertions I and reference words W, word error rate (WER) is `100 × Σ(S+D+I) / ΣW`. WER can exceed 100% through insertions. Divide each edit count by the same denominator for individual error rates. Character error rate (CER) uses Unicode codepoints after stripping outer whitespace, including internal spaces. Word comparisons split on whitespace. `scripts/audit_v5_languages.py::align` supplies the operation breakdown in the later experiments. Pool counts before dividing. Averaging per-clip percentages changes the question.

The general harness in `src/evaluation/evaluate.py` supports different reference preprocessing from the later scripts. Keep strict and normalized-reference scores separate. The paired experiments compare hypotheses on identical source audio using the original reference for each clip. Resample recording groups with replacement, retaining all their clips and paired systems, and compute the difference in corpus error rate on each draw. E07 uses 5,000 draws and the 2.5th and 97.5th percentiles. A negative candidate-minus-baseline change favors the candidate. These are nominal intervals across multiple exploratory slices.

| Panel | How it is used | Interpretation |
|---|---|---|
| E01/E03 original | `scripts/e01_train.py::panel` selects 180 VAANI targets, 60 per language in 156 groups, separate from the selection groups. | Fast is the fastest 15 per language, not a fixed threshold. Noise pool repeats the same 180 foregrounds in five conditions. |
| E05 | `scripts/e05_reserved.py` and `scripts/e05_verify_inputs.py` check group separation from the pinned pool and validation, source fields and audio digests. 80 clips per language. | English Common Voice, Hindi Lahaja and mixed VAANI confound language with source. The locked fast subset is rank-based. The panel has already been used. |
| E06 | `scripts/e06_diag.py::plan` creates 54 English, 60 Hindi and 60 mixed VAANI triplets. Each has a train, dev and test clip with distinct groups, 2–8 s, within 1 s and 0.45 reference words/s of the test target. | A gender preference is used. Devices are unmatched. Test groups exclude train and dev, and test texts exclude training text. Training membership does not prove individual gradient exposure. |
| E07 | `scripts/e07_eval.py::data` reuses E06 test and E05 original and competing speech, each scored separately. It checks BLAKE2b or SHA-256 audio identity and checks baseline text or token hashes. | Fast uses ≥3.5 words/s over the whole clip. The E06 test has 37 such clips, five English. E05 has 19, two English. Neither supports a reliable fast-English release decision. |

Do not describe any of these development panels as an untouched release test. Exact PCM hashes cannot exclude shared speakers under different identifiers, and historical use of other split material is possible. The E06 candidate inventory has 33 fast English, 66 fast Hindi and 60 fast mixed clips under this threshold. Additional independent speakers and sources remain necessary for release testing.

### Baseline recognition and noise

These figures come exclusively from `reports/E03/beam_scores.csv` on the E01/E03 panel. Original speech can contain existing ambient sound. The reported “noise pool” is a micro-average of five added-noise conditions, not the E05 original panel despite the nearly identical numerical value.

| E01/E03 condition | Greedy WER % | Experimental beam WER % |
|---|---:|---:|
| Original pooled | 30.94 | 29.96 |
| Original Indian English | 35.87 | 33.75 |
| Original Hindi | 27.69 | 26.20 |
| Original Hinglish | 29.91 | 30.19 |
| Natural fastest quartile | 32.70 | 32.32 |
| Café | 44.01 | 42.45 |
| Competing speech | 55.59 | 52.49 |
| Traffic | 36.11 | 34.55 |
| Office | 31.42 | 30.40 |
| Kitchen | 35.78 | 34.91 |
| Accelerated café | 46.74 | 45.07 |
| Noise pool | 40.58 | 38.96 |

`scripts/e01_train.py::mix` crops or repeats a background, removes its mean and scales it by `sqrt(mean(signal²) × 10^(−SNR/10) / mean(noise²))`, where SNR is the signal-to-noise ratio in decibels. The mixture is divided by the larger of one and its absolute peak. This controls clipping while retaining the signal/noise ratio. Whole-clip energy includes pauses. `scripts/e01_cache.py::signal` constructs 10 dB tests, including environmental recordings, competing voices and a separate 1.25× tempo café treatment. Natural fast speech is measured separately. `scripts/e05_parallel.py::wave` uses deterministic interfering Hindi utterances for the E05 speech condition.

- E01's 50% noise arm reduced competing WER from 55.59 to 53.62 but raised original WER to 31.38. E02 recalibration did not produce a reliable pooled win. E03 consistency and E04 predictor/joiner experiments did not replace the baseline. See `reports/E01/comparison.md`, `reports/E03/DECISION.md` and `EXPERIMENT_TRACKER.md`.
- E05 held exposure at 3,072 examples per arm. A repeated 384 unique recordings, B used 3,072. Each batch contained four clips per language and three augmented examples. `scripts/e05_plan.py` cycles speech and environmental sources at 12, 15 and 18 dB. The final diverse arm improved competing WER from 74.62 to 71.82 on E05, while original English worsened from 50.77 to 52.88. No promotion. See `reports/E05/RESULTS.md`.
- E06 reduced the waveform level by 20 dB on matched speech. Greedy WER rose from 26.51 to 28.18. Initial-level adjustment brought it to 27.01, but the same rule on original mixed speech worsened WER from 27.78 to 29.20. `scripts/e06_gain.py` is a sensitivity diagnostic. It does not physically characterize a microphone or establish a universal gain correction.

### E06 context isolation

The E06 diagnostic separates the ability to score familiar recordings from transfer to new recordings. Beam WER was 22.05% on matched training, 28.57% on dev and 25.29% on test. The test results for CTC, greedy and beam were 30.12%, 26.51% and 25.29%. Choosing the best of four surviving hypotheses with the true reference reached 21.82%. That oracle cannot be used in deployment. The mixed-language train-to-test beam gap was 7.33 percentage points, with a 95% interval of 1.60–13.31. It does not identify a unique speaker or microphone cause.

The timing diagnostic found no unknown targets or infeasible CTC alignments among 522 clips. The training ledger `reports/v5_r1_ctc.csv` has 181,385 feasible targets, 105 longer than available frames and 30 requiring extra repeat gaps. In the diagnostic sample, ≥3.5 words/s raises average target density from 0.490 to 0.678 tokens per output frame. Only four greedy frames reached the five-emission cap. A pervasive hard frame limit is poorly supported.

`scripts/e06_factor.py` changes attention visibility and convolution chunking independently on the same frozen model and 174 matched test utterances. `reports/E06/context.txt` records the paired results.

| Greedy diagnostic | WER % | Meaning |
|---|---:|---|
| V5 mask and convolution | 26.51 | Same saved weights |
| Unlimited past attention only | 26.47 | Little measured change |
| Unlimited future attention, bounded past | 25.43 | Uses future information |
| All attention, original convolution | 25.38 | Removes attention mask |
| Original attention, unrestricted convolution | 24.21 | 2.30-point gain, 95% interval 1.30–3.32 |
| Both unrestricted | 23.85 | 2.66-point gain, effects overlap |

With the original attention mask, unrestricted convolution changed English 27.94→24.70, Hindi 24.08→22.42 and mixed 27.78→25.53. The convolution change includes extra context and altered boundary scaling. It is evidence of a cost of chunk handling, not proof of a broken cache. Future information can propagate through successive layers even when the attention mask is unchanged.

`scripts/e06_final.py::RevisingStream` streams ordinary beam partials and revises 1–12 s utterances using a separate full-context CPU model at finalization. Longer utterances fall back to streaming. E06 matched original beam WER went from 25.29 to 23.72. On E05 original it went from 40.58 to 39.09 and on E05 competing from 74.62 to 70.98. Fast results differed between panels (24.02→21.90 on E06 and 38.63→40.00 on E05). The E05 original full-pass compute distribution was 658 ms median and 1,448 ms at the 95th percentile under concurrent replay. This is added computation, not the microphone's total latency. The additional delay and inconsistent fast results prevented promotion.

## 10. E07 bounded convolution experiment

**Experimental implementation present. Production integration absent. Acceptance unverified.** `scripts/e07_stream.py::build` loads a dedicated model for each setting. Its changes are confined to those in-memory instances. It preserves the checkpoint, tokenizer, attention geometry and width-four search. No E07 training is involved. The CPU stream uses the same hash-checked loader and a separate model object per arm.

| Arm | Additional audio | Chunkwise filter input | Boundary multiplier |
|---|---:|---|---|
| A | 0 ms | Original V5 | Learned V5 grid |
| B80 / B160 | 80 / 160 ms | Left cache, center, bounded preview | Learned V5 grid |
| C | 0 ms | Original center only | One |
| D80 / D160 | 80 / 160 ms | Left cache, center, bounded preview | One |

A is the zero-additional-lookahead parity control. C is an intentional scaling intervention at zero added latency. B versus A compares restored context with normal scaling. D versus C compares context with neutral scaling. C versus A and D versus B isolate the multiplier at fixed context. The context intervention includes access to the left cache in the chunkwise branch. A comparison against A alone cannot attribute every gain to future audio. Neutral scaling removes both edge corrections and is not an exact reconstruction of E06's utterance-wide edge profile.

### End-to-end bound

`Stream.push` uses one waveform cutoff for all stacks. Let p be extra 20 ms positions, either 0, 4 or 8. For zero-based center j, the exclusive sample cutoff is `5120j + 7440 + 320p`. A full regular window therefore consumes at most 7,440 / 8,720 / 10,000 samples (465 / 545 / 625 ms from its start). With 20 ms arrivals, the first eligible packets are 24 / 28 / 32 (480 / 560 / 640 ms). These are minimum audio-arrival thresholds, not first-token promises.

- The embedding retains the left cache after the center. Only real samples up to the cutoff enter its frontend. The tail pads missing ConvNeXt context at end of stream.
- Each encoder stack uses the same provisional suffix at its own resolution. `attention` zeros preview keys for center queries, expires the oldest chunk for preview queries and renormalizes. Preview can affect center representations through the convolution branch.
- `convolution` commits only the center's last r inputs. `Stream._block` restores attention history by undoing the provisional shift at each resolution, using `ceil(preview/d)`. It increments the processed count by the center size and sends only center outputs to beam search. The next invocation recomputes preview content. Future access cannot accumulate a separate 160 ms per layer.
- Extra computation comes from recomputing provisional frames and handling revised cache windows. At 0 ms the A path delegates to the original `BeamStream`. `offline` uses a full-wave frontend with equivalent committed encoder windows for the variants. It does not serve as an independent reimplementation of the modified encoder.

`scripts/e07_tests.py` checks exact A packet behavior, packet partitions of 137, 320, 20,001 samples and whole input, short tails around the convolution threshold, finalization and cutoff perturbations. `reports/E07/checks.txt` records all six configurations. Changing samples after the selected cutoffs yielded identical committed frames. Changing the final 10 ms inside those cutoffs produced nonzero effects. These finite probes support the bound and do not by themselves qualify accuracy.

`scripts/e07_eval.py` records hypotheses, edit operations, PCM hashes, resource use and sampled parity. `scripts/e07_paced.py` measures wall-clock replay on 24 matched targets per configuration. `scripts/e07_stats.py` defines separate aggregates by panel, language and speed and paired factor contrasts. `scripts/e07_report.py` checks agreement between paced and bulk replay. A file with some rows is not a signed-off experiment.

**Decision rule.** Require at least 1.0 percentage point overall WER improvement against the identical beam baseline, no language or adequately measured fast-speech regression above 0.5 points, correct bounded operation and acceptable measured end-to-end latency. A numeric product latency ceiling is **Not verified**. The fast-English gate remains **unverified** even if its small sample improves. No configuration is approved by this document.

### E07 measurements available in the checkout

These are diagnostic measurements from the per-arm files in `reports/E07/`. They are separate from the live qualification measurements in section 11. Original WER and CER are pooled per panel, with percentages shown as **WER / CER**. Each replay uses the same V5 average and width-four beam. E05 and E06 are different populations.

| Arm | E06 original, 174 | E05 original, 240 | First partial median / p95 ms | Final median / p95 ms | CPU RTF | Sampled RSS MiB |
|---|---|---|---|---|---:|---:|
| A | 25.29 / 11.40 | 40.58 / 21.39 | 596 / 620 | 113 / 158 | 0.339 | 532 |
| B80 | 24.93 / 11.00 | 40.44 / 21.56 | 695 / 746 | 173 / 226 | 0.386 | 515 |
| B160 | 24.66 / 10.84 | 39.96 / 21.43 | 778 / 822 | 218 / 282 | 0.407 | 473 |
| C | 25.97 / 12.07 | 41.73 / 22.27 | 594 / 852 | 107 / 169 | 0.323 | 471 |
| D80 | 24.80 / 11.14 | 40.66 / 21.32 | 690 / 718 | 172 / 220 | 0.372 | 530 |
| D160 | 24.12 / 10.95 | 40.41 / 21.41 | 767 / 806 | 197 / 230 | 0.366 | 479 |

Timing uses `reports/E07/paced.jsonl`. All 144 paced transcripts matched their corresponding bulk replay. This is a separate 24-clip sample per arm, four per language/rate cell. First partial is wall time since the start of audio delivery. Final delay is remaining time after the waveform ends. The 95th percentile (p95) is sensitive to this small sample. CPU real-time factor (RTF) here uses process CPU seconds divided by audio seconds. Resident set size (RSS) is the highest sampled process working set, including Python and libraries. Shared laptop load and allocator reuse make these observations unsuitable for comparing model sizes.

D160 improved original WER by 1.17 points on E06 but only 0.17 on E05. B160 had the lowest E05 original WER among the six, a 0.62-point improvement, with slightly higher CER than A. Neutralizing scaling alone worsened both original panels. No tested arm met a one-point improvement on both original panels. The limited fast-English sample prevents an all-language release claim.

### Paired diagnostics and acceptance status

The six raw files `reports/E07/A.jsonl`, `reports/E07/B80.jsonl`, `reports/E07/B160.jsonl`, `reports/E07/C.jsonl`, `reports/E07/D80.jsonl` and `reports/E07/D160.jsonl` each contain 654 streams. All 198 sampled full-wave versus packet token checks matched. For modified configurations the comparator shares the bounded encoder implementation. Agreement tests packet handling, not independent correctness of every modified encoder operation.

In both tables, **matched** means E06 original, **original** means E05 original and **speech** means E05 competing. The first gives total edit counts and paired WER changes in points relative to A. The second gives WER / CER percentages by language and by foreground reference rate. “Normal” includes all clips below 3.5 words/s, including slow speech. These are development measurements and the intervals are exploratory.

| Panel | Arm | WER / CER | S / D / I | Change [95% interval] |
|---|---|---:|---:|---:|
| matched | A | 25.29 / 11.40 | 461 / 57 / 43 | +0.00 [+0.00, +0.00] |
| matched | B80 | 24.93 / 11.00 | 458 / 51 / 44 | -0.36 [-1.31, +0.57] |
| matched | B160 | 24.66 / 10.84 | 456 / 52 / 39 | -0.63 [-1.57, +0.34] |
| matched | C | 25.97 / 12.07 | 480 / 60 / 36 | +0.68 [-0.22, +1.56] |
| matched | D80 | 24.80 / 11.14 | 453 / 57 / 40 | -0.50 [-1.39, +0.41] |
| matched | D160 | 24.12 / 10.95 | 441 / 58 / 36 | -1.17 [-2.18, -0.17] |
| original | A | 40.58 / 21.39 | 1151 / 174 / 122 | +0.00 [+0.00, +0.00] |
| original | B80 | 40.44 / 21.56 | 1150 / 173 / 119 | -0.14 [-1.02, +0.75] |
| original | B160 | 39.96 / 21.43 | 1135 / 180 / 110 | -0.62 [-1.57, +0.37] |
| original | C | 41.73 / 22.27 | 1168 / 204 / 116 | +1.15 [+0.33, +1.99] |
| original | D80 | 40.66 / 21.32 | 1135 / 190 / 125 | +0.08 [-0.82, +0.99] |
| original | D160 | 40.41 / 21.41 | 1124 / 201 / 116 | -0.17 [-1.21, +0.89] |
| speech | A | 74.62 / 50.56 | 1876 / 181 / 604 | +0.00 [+0.00, +0.00] |
| speech | B80 | 74.79 / 50.40 | 1879 / 160 / 628 | +0.17 [-0.88, +1.22] |
| speech | B160 | 74.68 / 50.42 | 1872 / 153 / 638 | +0.06 [-1.18, +1.32] |
| speech | C | 73.50 / 50.65 | 1842 / 244 / 535 | -1.12 [-2.40, +0.11] |
| speech | D80 | 74.28 / 50.69 | 1862 / 204 / 583 | -0.34 [-1.50, +0.78] |
| speech | D160 | 74.17 / 50.40 | 1861 / 190 / 594 | -0.45 [-1.59, +0.69] |

| Panel | Slice | Clips | A | B80 | B160 | C | D80 | D160 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| matched | en | 54 | 26.24 / 10.79 | 26.75 / 10.76 | 26.24 / 10.89 | 26.75 / 10.79 | 25.38 / 10.19 | 25.21 / 10.12 |
| matched | hi | 60 | 23.31 / 10.01 | 23.06 / 9.88 | 22.68 / 9.58 | 23.44 / 10.19 | 22.80 / 9.58 | 21.78 / 9.25 |
| matched | hi-en | 60 | 26.48 / 13.13 | 25.41 / 12.18 | 25.41 / 11.91 | 27.78 / 14.78 | 26.24 / 13.29 | 25.53 / 13.13 |
| matched | normal | 137 | 25.78 / 11.26 | 25.78 / 11.03 | 25.65 / 11.05 | 26.21 / 11.88 | 25.34 / 11.13 | 24.66 / 11.01 |
| matched | fast | 37 | 24.02 / 11.79 | 22.71 / 10.91 | 22.06 / 10.25 | 25.33 / 12.63 | 23.37 / 11.18 | 22.71 / 10.79 |
| original | en | 80 | 50.77 / 22.83 | 50.07 / 23.39 | 50.63 / 24.08 | 51.61 / 23.50 | 51.05 / 23.16 | 50.63 / 23.36 |
| original | hi | 80 | 46.20 / 25.93 | 44.91 / 24.78 | 44.64 / 25.09 | 47.11 / 26.64 | 45.19 / 24.88 | 44.45 / 25.18 |
| original | hi-en | 80 | 32.97 / 17.62 | 33.77 / 18.51 | 32.75 / 17.68 | 34.39 / 18.72 | 33.65 / 18.02 | 33.77 / 17.93 |
| original | normal | 221 | 40.90 / 21.23 | 40.31 / 21.18 | 39.66 / 21.07 | 41.75 / 22.00 | 40.48 / 20.92 | 40.15 / 21.02 |
| original | fast | 19 | 38.63 / 22.41 | 41.18 / 24.00 | 41.76 / 23.73 | 41.57 / 24.00 | 41.76 / 23.91 | 41.96 / 23.95 |
| speech | en | 80 | 120.06 / 85.15 | 120.48 / 84.95 | 122.02 / 85.56 | 116.55 / 83.87 | 120.20 / 85.70 | 120.62 / 86.23 |
| speech | hi | 80 | 75.53 / 47.95 | 75.16 / 48.14 | 75.16 / 47.70 | 74.89 / 48.73 | 74.70 / 47.87 | 75.44 / 47.76 |
| speech | hi-en | 80 | 55.68 / 36.05 | 56.07 / 35.66 | 55.22 / 35.72 | 55.22 / 36.30 | 55.45 / 36.13 | 54.60 / 35.33 |
| speech | normal | 221 | 77.59 / 52.71 | 77.55 / 52.36 | 77.36 / 52.26 | 76.18 / 52.74 | 77.19 / 52.64 | 77.06 / 52.29 |
| speech | fast | 19 | 56.86 / 36.59 | 58.24 / 37.64 | 58.63 / 38.50 | 57.45 / 37.05 | 56.86 / 38.05 | 56.86 / 38.18 |

D160 reduced substitutions on E05 original from 1,151 to 1,124 but increased deletions from 174 to 201. Its E06 original WER interval excludes zero, while its E05 original interval includes zero. Fast E05 WER rose from 38.63 to 41.96. On competing speech C had the lowest WER but higher CER and more deletions than A. There is no uniform ranking across conditions. Keep V5 as the baseline. The smallest additional context comparison would enable the cached left inputs alone with zero new right input and the original edge multiplier. It would separate the two effects currently bundled in B. This is a proposed diagnostic, not an implemented arm.

## 11. Performance, deployment and integration

### Measurement contracts

RTF below one means processing took less aggregate time than the duration of the input. It does not guarantee low latency on every packet. Wall-clock RTF, CPU time RTF and simulated packet availability must be labeled separately.

| Evidence | Scope | Measurement |
|---|---|---|
| `reports/model2_v5_averaged_qualification/streaming_metrics.json` and `reports/model2_v5_averaged_qualification/stream_bench.py` | 36 clips, 224.396 s, two CPU threads, greedy, scheduled packet availability from measured processing | CPU RTF 0.159, simulated first partial median 1,009 ms / p95 1,813 ms, flush 45.9 / 85.0 ms, after-audio 88.8 / 108.6 ms. Process peak working set 1,108.82 MiB. GPU RTF 0.265 in its recorded run. |
| `reports/E05/stream_summary.json` | 21 CPU beam checks on V5, unpaced | All 21 matched offline tokens. RTF 0.215, median input consumed before a partial 480 ms, flush median 59.1 ms / p95 100.2 ms. |
| `src/streaming/live_v5.py::capture` | Real microphone | Logs stop-to-final and start-to-final, callback latency, peak queue, inference RTF and resource samples. An individual user's device figures are **Not verified**. |

Flush time is the cost of finalizing residual state. After-audio delay also includes queued compute. Stop-to-final can include device shutdown and queue drain. The time to the first nonblank additionally depends on leading silence, predictor decisions and packet arrival. The encoder's 40 ms output spacing is not a word timestamp accuracy guarantee.

### Deployment paths

```mermaid
flowchart TD
  A[V5 average and tokenizer] --> Check[Hash and metadata validation]
  Check --> PT[PyTorch evaluation model]
  PT --> Win[Windows CPU application]
  PT --> GPU[Optional CUDA backend and offline evaluation]
  Win --> Capture[Capture and local session replay]
  Compatible[Compatible checkpoint schema or synthetic preset] --> Export[Streaming ONNX export tooling]
  Export --> Graphs[Encoder with state plus decoder plus joiner]
  Graphs --> Runtime[ONNX Runtime validation and optional INT8]
  A -. schema compatibility required .-> Export
  Runtime -. planned qualification .-> Android[Android]
  Runtime -. planned qualification .-> IOS[iOS]
  PT -. planned service wrapper .-> Cloud[Cloud session service]
```

| Target | Verified implementation | Outstanding work |
|---|---|---|
| Windows laptop | `Test-Microphone.cmd`, Tkinter UI, sounddevice, PyTorch CPU by default. `scripts/live_v5.py` also accepts CUDA. `requirements-live-v5.txt` records live dependencies. | Verify target hardware, long sessions, device switching, privacy and installer behavior. |
| Android | General export machinery exists. A packaged Android V5 app and measured on-device streaming are **Not verified**. | Implement native capture, exact features, cache ownership, end-of-stream tests and thermal profiling. |
| iOS | A shipping iOS model, capture adapter and hardware benchmark are **Not verified**. | Validate mobile runtime support, audio session changes and the same PCM-to-token contract. |
| Cloud | Python model and per-utterance stream objects can be embedded in a process. Kaggle jobs are training infrastructure. A hosted streaming protocol is **Not verified**. | Isolate state per connection, handle ordering/backpressure, cancellation, privacy and capacity limits. |

`scripts/export_zipformer2_onnx.py` provides Open Neural Network Exchange (ONNX) opset 13 export wrappers for encoder, decoder and joiner, with explicit state inputs and outputs. The encoder wrapper incorporates CMVN and the encoder projection. The application still owes the precise log-Mel features, decoder loop, state lifecycle and tokenizer. The export separates prediction and acoustic projections from the final joiner. Dynamic signed 8-bit (INT8) quantization targets MatMul in all three graphs and Gather in the decoder. It does not quantize every convolution or turn the application into a 16 MB package.

**Compatibility discrepancy.** `load_model` in the export script reads `meta["vocab"]`, while the approved average stores `meta["vocab_size"]`. The general exporter cannot be assumed to accept that artifact unchanged. `experiments/arch_redesign/export_random_v1024/` contains random-initialization export artifacts with a different vocabulary. Their size and performance are not V5 deployment measurements. The runtime must carry state outputs into the next encoder invocation and feed the decoder the correct signed padding IDs. A graph that accepts a full regular chunk still needs a separately validated short-tail path. The exact V5 INT8 size, quality delta and phone RTF are **Not verified**. Port qualification should compare features, state tensors, ragged final blocks and transcripts before measuring quantization loss.

### Practical read-only runtime example

The following snippet assumes the repository root and the same prepared Python environment and import search paths as the launcher. It reads a local waveform, does not write audio, and returns the full greedy transcript. Use `Session` when input rates, channels and packet offsets must be validated in real time.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.prefix) / "live_deps"))
import torch
from src.audio.features import decode_audio
from src.streaming.live_v5 import load
from src.streaming.v5_r1 import V5Stream

def transcribe(path):
    model, tokenizer = load("cpu")
    stream = V5Stream(model)
    pcm = torch.from_numpy(decode_audio(path, target_sr=16000))
    for packet in pcm.split(320):
        stream.push(packet)
    stream.push(pcm[:0], final=True)
    return tokenizer.decode(stream.dec["hyps"][0])
```

In a long-running application load the model once outside this function. Keep the stream local to the utterance. A beam client needs the experimental wrapper's revisable-prefix contract instead.

## 12. Limitations and roadmap

These are engineering priorities. None authorizes a new training run or release.

| Area | Current implementation | Known limitation | Next engineering action |
|---|---|---|---|
| Accuracy | Averaged V5 with joint training and greedy live search | Substitutions remain high even on training samples | Use paired word contrasts on matched audio to attribute remaining errors before changing capacity |
| Fast speech | True-rate and rank-based slices | Only five and two threshold-fast English targets in E06 and E05 | Freeze a new speaker-separated, rate-balanced English confirmation set |
| Background noise | Deterministic mixes and competing-speech tests | Strong interference and deletion trade-offs | Validate with disjoint foreground and interfering speakers, multiple SNRs and real recordings |
| Hinglish generalization | Shared codepoint model | Matched train-to-test gap, source concentration | Collect or qualify new speaker groups with original mixed-script references |
| Short utterances | Exact tail flushing | Only 114 mixed training clips below two seconds | Add an independent short-turn benchmark with onset and end truncation checks |
| Streaming latency | 320 ms step and retained cache | First emission and flush depend on compute and speech onset | Profile on target CPUs with packet arrival, queue and post-audio timing separated |
| Convolution context | V5 causal plus chunkwise branches | E06 unrestricted benefit does not transfer uniformly | Separate left restoration from additional right context using the same scaling grid |
| Lookahead | E07 experimental 80/160 ms preview | Extra computation, limited English fast evidence | Require measured application latency budget and fresh confirmation before adoption |
| Decoder | Greedy live, width-four CPU beam in experiments | Partial revisions and small original Hinglish regression in E03 | Test revision stability and language-specific deltas with fixed weights |
| Dataset diversity | Multi-source, group-aware manifests | Group IDs can be coarse and devices are incompletely characterized | Track speaker, device, source and noise provenance separately |
| Mobile deployment | General ONNX tooling | Average metadata incompatibility and unverified phone parity | Add a compatible export reader in a separate engineering change and qualify the frontend |
| Model compression | Selective dynamic INT8 export path | Actual packaged V5 size and accuracy unknown | Benchmark 32-bit floating point versus INT8 on identical languages and conditions |
| Multilingual expansion | Current three working labels, Latin and Devanagari inventory | No validated coverage of 22 Indian languages | Define language-specific script inventories, missing symbols, independent references and a migration plan |

## 13. Source index

| Component | Implementation file | Main class/function | Purpose |
|---|---|---|---|
| Launcher | `scripts/live_v5.py` | App | Device selection, backend, worker and events |
| Device input | `src/streaming/live_v5.py` | load, Inbox, Session, capture, replay | Artifact validation, PCM order, resampling, local recording and replay |
| Features | `src/audio/features.py` | decode_audio, LogMel, mel_filterbank | File decode and spectral frontend |
| Corpus | `src/data/packed.py` | PackedAudio, duration_batches, bucket_batches, collate | Memory maps, batch packing, lengths |
| Reference policy | `scripts/v5_r1_data.py` | target, reason | Verify derived labels and feasibility |
| Vocabulary | `src/text/tokenizer.py` | Tokenizer, split_units | Codepoint lookup and concatenation |
| Unicode adapter | `src/text/v5_p250.py` | encode, canonical, decode | Specific U+0931 exception and NFC scoring |
| Transducer | `src/models/zipformer2/asr_model.py` | Zipformer2Transducer | Normalization, encoder, heads, joint logits and greedy decoder |
| Embedding | `src/models/zipformer2/subsampling.py` | Conv2dSubsampling | Spatial convolution and streaming ConvNeXt cache |
| Encoder | `src/models/zipformer2/zipformer.py` | Zipformer2, Zipformer2EncoderLayer | Multirate execution, visibility, relative attention and states |
| Convolution | `src/models/zipformer2/scaling.py` | ChunkCausalDepthwiseConv1d, BiasNorm | Edge scale, causal cache and normalization |
| Predictor | `src/models/zipformer2/decoder.py` | Decoder | Finite-history embedding and grouped convolution |
| Joiner | `src/models/zipformer2/joiner.py` | Joiner | Acoustic and prefix projections, label logits |
| Stream | `src/streaming/v5_r1.py` | V5Stream.push, _finish | Sample buffer, state updates and exact tail |
| CTC recognition | `src/decoding/ctc.py` | greedy_ids, greedy_decode | Collapse and remove blanks |
| Beam | `scripts/e03_stream_beam.py` | BeamState, BeamStream | Reusable prefix projections and revisable beam results |
| Optimization | `src/models/zipformer2/optim.py` | ScaledAdam, Eden | Adaptive clipping and learning rate |
| Historical trainer | `src/training/train_arch.py` | _sync_grads and training loop | Duration-based batches and distributed gradients |
| Continuation | `src/training/v5_r1.py` | initialize, losses, commit, save, restore | Migrated optimizer and feasible CTC |
| Pilot | `scripts/v5_p250_device.py` | main | Two-device fixed plan and restoration assertions |
| Averaging | `reports/model2_v5_averaged_qualification/preserve.py` | Top-level preservation script | Construct and verify inference-only equal blend |
| Metrics | `src/evaluation/metrics.py` | edit_distance, wer, cer | Corpus error counts |
| Context probe | `scripts/e06_factor.py` | main | Separate attention and convolution interventions |
| Final revision | `scripts/e06_final.py` | FinalPass, RevisingStream | Optional utterance-wide second pass |
| Bounded preview | `scripts/e07_stream.py` | build, Stream, offline | Isolated finite waveform and cache policy |
| Export | `scripts/export_zipformer2_onnx.py` | load_model, OnnxEncoder | Streaming graph export and dynamic quantization |

### Consolidated parameter reference

The saved model preset is the authoritative V5 architecture configuration. Values from other stages are labeled explicitly.

| Component | Parameter | Actual value | Source file |
|---|---|---|---|
| Input | Model PCM, replay packet | 16 kHz mono float32, 320 samples | `scripts/e07_eval.py` |
| Features | Window / hop / FFT / bins | 400 / 160 / 512 / 80 | `src/audio/features.py` |
| Features | Mel range, log floor | 20–8,000 Hz, additive 1e−6 | `src/audio/features.py` |
| Global CMVN | Vectors | 80 means, 80 standard deviations | `src/models/zipformer2/asr_model.py` |
| Embedding | Channels / flatten / output | 8, 32, 128 / 2,432 / 192 | `src/models/zipformer2/subsampling.py` |
| V5 encoder | Stacks × layers, widths | 6 × 2, 192/224/224/224/224/192 | `reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt` |
| V5 encoder | Divisors / heads / kernels | 1,2,4,8,4,2 / 4,4,4,8,4,4 / 31,31,15,15,15,31 | Same checkpoint preset |
| Attention | Query, key, value, positional head, position input | 32, 32, 12, 4, 48 | Same checkpoint preset |
| Training | Feed-forward base widths | 448, 576, 640, 640, 576, 448 | Same checkpoint preset |
| Stream | Center / left history / advance | 16 / 128 at 50 Hz / 5,120 samples | `src/streaming/v5_r1.py` and preset |
| Stream | Regular input and output | 45 log-Mel frames → 8 × 224 | `src/models/zipformer2/asr_model.py` |
| Stream | Initial state, single CPU stream | 74 tensors, 1,295,876 bytes excluding decoder and object overhead | `Zipformer2Transducer.init_stream_state` in `src/models/zipformer2/asr_model.py` |
| Output | Token count / blank / unknown / space | 101 / 0 / 1 / 2 | `tokenizers/cp_test4_v1.json` |
| Prediction | History, embedding, groups | 8, 256, 64 | `src/models/zipformer2/decoder.py` and preset |
| Joiner / CTC | Joiner hidden / CTC dropout | 256 / 0.1 | `src/models/zipformer2/asr_model.py` and preset |
| Search | Greedy cap / experimental width and cap | 5 / 4 and 5 | `src/models/zipformer2/asr_model.py`, `scripts/e03_stream_beam.py` |
| Pilot | GPUs / global microbatches / examples per update | 2 T4 / 4 / 48 | `scripts/v5_p250_device.py` |
| Pilot | Training target / CTC weight | Verified normalized original / 0.3 on feasible targets | `src/training/v5_r1.py` |
| Pilot | Rate, clipping scale, schedule | 0.045 base, 2.0, Eden 7500 / 3.5 / 464 h, 500 warmup | `src/training/v5_r1.py`, `configs/model2_v5_q2.yaml` |
| Pilot | Update span and saves | 36,200→36,450, midpoint and end | `scripts/v5_p250_device.py` |
| E07 | Additional context | 0 / 80 / 160 ms total | `scripts/e07_stream.py` |

## 14. Verification and maintenance

A read-only CPU shape check with the approved checkpoint and one second of zeros produced `[1,98,80]` features, 45 embedding positions, stack output widths 192, 224, 224, 224, 224, 192, `[1,23,224]` final encoder output and `[1,23,101]` CTC logits. A separate regular streaming call on 7,440 samples produced `[1,8,224]`. The one-second result has 23 positions because valid windows and valid frontend convolutions consume edge context. The nominal rate is 25 Hz.

| Check | Repository evidence | Failure to investigate |
|---|---|---|
| Parameter and model behavior | `tests/test_zipformer2.py` and the loader assertions | Wrong preset, tokenizer or weights |
| Window and cache parity | `tests/test_v5_streaming_parity.py` | Incomplete windows, odd tails, scale width, interleaved state |
| Live capture | `tests/test_live_v5.py` | Device/packet errors, input accounting, session isolation |
| E07 prefix dependency | `scripts/e07_tests.py` | Future access beyond cutoff, changed zero path, cache contamination or double finalization |
| Language and condition regressions | `reports/E03/beam_scores.csv`, `reports/E05/RESULTS.md`, `reports/E06/context.txt` | Comparing mismatched panels or using a diagnostic oracle as deployed accuracy |

For future revisions, verify hashes and preset before shape checks. Test the frontend separately from the decoder, then check stateful packet replay against the same offline geometry. Keep the test panel, language, rate definition, channel condition, decoder and timing convention attached to every result. The tests above are implementation references, not an assertion that every historical test has passed in this checkout.
