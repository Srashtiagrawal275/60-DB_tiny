# Browser final-word correction for V5

22 December 2026 · Local FP32 ONNX build · No training or deployment

## Reproduction and cause

With the original browser export, Hindi-03 ended in हुआ ह and Hinglish-03 ended in रही ह. The Python outputs ended in हुआ है and रही है. Browser file playback and two different packet sizes agreed with each other on each failure. The mismatch survives microphone bypass and occurs at finalization.

The previous browser export represented every window as a complete 45-frame input and only truncated the decoder loop. Zero-filled audio at the end therefore influenced the last real encoder activations. In Python the last window contains only complete feature frames. ConvNeXt sees zero right context after the convolution, and the encoder receives exactly the remaining real embeddings.

## Changes

- [Browser inference](../hf_model2/static/inference.src.js) now passes the real number of convolution frames as a separate int64 input. Each full step uses 19 frames including three for lookahead, consumes 16 and advances 5,120 samples. The last window may contain 17 or 18 frames, so the worker handles a possible second step. A shape check prevents a silent decoder length mismatch.
- [ONNX export](../hf_model2/export_tail.py) zeros invalid convolution outputs before ConvNeXt, trims embeddings before attention and repeats the final valid frame for incomplete downsampling groups. The depthwise convolution scale uses the actual width for a short first block and the nominal width after earlier blocks.
- The same tokenizer, joiner, decoder and trained parameters are used. No suffix, dictionary or language-specific correction is applied. The encoder is 66,057,584 bytes, up from 64,234,673. The worker and encoder must be released together. The cache uses the new encoder digest.

## Boundary tests

The [independent projection test](../hf_model2/test_tail.py) uses deterministic synthetic PCM and the original Python V5Stream code. It checks 18 possible tail lengths both with and without a prior complete block. Absolute tolerance is 0.001 on projected activations.

| Export | Short first block | After previous block |
|---|---:|---:|
| Original fixed window | 0/18 | 0/18 |
| Variable length, fixed scale grid | 3/18 | 18/18 |
| Final variable length and scale grid | 18/18 | 18/18 |

The maximum absolute projection difference on the final version was 0.0000062. These are numerical comparisons. Differences in activations do not always change the predicted word.

## Reproduction

Run from the project root. The first three commands regenerate the local assets. The tests use local CPU and a simulated microphone in headless Chrome.

~~~powershell
.venv310gpu\Scripts\python.exe hf_model2/export_web.py
.venv310gpu\Scripts\python.exe hf_model2/bundle.py
.venv310gpu\Scripts\python.exe hf_model2/build_live.py
.venv310gpu\Scripts\python.exe hf_model2/test_tail.py
node hf_model2/test_worklet.js
node hf_model2/test_capture.js --panel --full
~~~

[Validation rows](../reports/v5_noise/browser_panel.json) contain the zero-based row in the [Python reference file](../reports/model2_v5_streaming_parity/final_comparison.csv), transcript equality after trimming outer whitespace, worker elapsed seconds and audio seconds. Raw speech stays local. The panel test streams 5,120-sample packets as fast as possible, followed by an explicit end. Timing measures throughput on this computer. A mobile device and physical microphone were not tested.

## Artifact integrity

- Averaged checkpoint SHA-256 — bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a
- Final encoder SHA-256 — c6ff9ae21140b21849a84fb20846d71eb6d9c8bb799c81e4a4d0a8daabeb9b1f

## Final Chrome validation

- All 300/300 streamed transcripts matched the stored Python output. The worker processed 1,592.86 s of audio in 145.64 s, for an aggregate real-time factor of 0.091. The 95th percentile per clip was 0.101.
- All nine demo files matched Python, including Hindi-03 and Hinglish-03. Both 512- and 1,901-sample packets matched file mode on every example.
- All five simulated microphone trials matched their WAV replays with a normal flush and no detected gaps or stalls. The worklet tests passed through 60 seconds.
- A fresh isolated export reproduced the SHA-256 digests of the tested encoder, decoder, joiner and metadata byte for byte.

| Chrome simulated capture | First text, ms | Stop to final, ms |
|---|---:|---:|
| Raw | 485 | 40 |
| Browser defaults | 491 | 39 |
| Suppression only | 489 | 35 |
| Gain only | 802 | 36 |
| Echo cancellation only | 469 | 34 |

One gain-only trial took about one extra 320 ms step for first text compared with the earlier 486 ms measurement. The remaining modes were within 16 ms of their earlier first-text values. Each mode was tested once in this run under concurrent CPU load. These measurements cannot establish a systematic latency change. The tests do not measure recognition in real noise or spontaneous fast speech.

## Controlled CPU comparison

[Comparison script](../hf_model2/compare_tail.py) and [per-clip results](../reports/v5_noise/encoder_comparison.csv). The optional comparison uses the locally preserved previous_encoder.onnx. Both ONNX graphs receive the same Python LogMel features from complete windows, with silence features filling unused slots. This isolates encoder behavior. The old browser instead padded partial PCM before extracting features, so the older CPU score is not a measurement of the hosted demo.

| CPU ONNX encoder | Matching Python | Word errors / 4,392 | WER | Inference seconds |
|---|---:|---:|---:|---:|
| Previous | 228/300 | 1,424 | 32.42% | 91.51 |
| Updated | 300/300 | 1,388 | 31.60% | 103.89 |

39 recordings had fewer word errors and six had more. On some utterances the previous output was closer to the human reference. Matching Python does not imply a correct transcript. CPU ONNX processing took about 13.5% longer in this run. Timings exclude feature extraction and include greedy decoding. The runs were interleaved during other tests. Validate sustained latency on the target phones before release.
