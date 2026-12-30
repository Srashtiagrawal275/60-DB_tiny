# Model 2 V5 streaming parity

The averaged 36,200 / 36,450 checkpoint produced **300/300 identical transcripts and token sequences**, up from 282/300. All 18 previously discrepant recordings now match. The original two separate historical cases also passed. This qualifies CPU greedy finalization on the tested prerecorded audio. Live capture, device latency, other precision modes and deployment remain untested here.

## Baseline and reference

I read the [investigation](MODEL2_V5_STREAMING_DISCREPANCY_INVESTIGATION.md), verified the recorded input hashes, archived the original code and scores in [original_state.zip](../reports/model2_v5_streaming_parity/original_state.zip) and reproduced both saved token sequences and transcripts for each of the 18 failures before editing. [Baseline](../reports/model2_v5_streaming_parity/baseline.json) records their PCM hashes. For the other 282 clips the pre-fix streaming values come from the prior qualification. The post-fix replay ran both modes independently on all 300 and required every offline token and transcript to match the archived result.

## Why the fixes work

### Final feature windows

In `src/streaming/v5_r1.py`, `V5Stream._finish` padded the residual waveform to the next hop. Offline `LogMel.forward` unfolds uncentered 400-sample windows at 160-sample hops. Window i spans [160i, 160i + 400) samples at 16 kHz. A remainder below one hop cannot form another complete window. Each 7,440-sample full input covers 45 windows and advances 32 hops (320 ms), reusing the lookahead.

The controlled replay compared padded and original PCM with identical ConvNeXt history against offline embeddings. On 9/18 clips padding added a convolution frame. Even when the valid output count was correct, that frame supplied unintended right context. Using only complete windows reduced maximum absolute tail embedding error from 0.357488 to 4.18 × 10⁻⁷ or less. The fix extracts features directly from the residual PCM, checks the convolution length against the valid count and supplies the three zero context positions at the ConvNeXt boundary. CMVN is unchanged. This alone resolved 6/18 discrepancies.

### Learned convolution scales

Offline `ChunkCausalDepthwiseConv1d.forward` pads the last block to the nominal chunk width, applies learned edge scales and trims the output. It clamps width to utterance length for a whole utterance shorter than a block. The vendored reference in `third_party_reference/icefall_zipformer_2026-12-14/scaling.py` follows this rule. Streaming had recomputed both edge scales on the shorter tail, shifting the right edge.

The adapter now requests nominal width after a preceding block. In `src/models/zipformer2/zipformer.py`, the streaming encoder, downsampling wrapper, encoder layers and both convolution branches pass the optional width through, adjusted for each stack (16, 8, 4, 2, 4, 8). In `src/models/zipformer2/scaling.py`, `streaming_forward` selects the valid prefix of the nominal scale. Default width still follows input length. The convolution already has zero right padding. Only real frames enter caches, attention and decoding. Preserve these local edits if refreshing the vendored files.

A seeded test with real learned scales on the first layer's first convolution in each stack covered 42 stack/length combinations. Full widths matched before and after. Maximum absolute error on partial widths fell from 8.57823 to zero. With both fixes the remaining 12 failures resolved. The staged replay measures incremental effects in this order, without assigning a unique cause to every clip. See [implementation diff](../reports/model2_v5_streaming_parity/implementation.diff).

## Paired results

The fixed Vaani panel covers 251 speaker IDs and 1,592.86 seconds. Each row pools word edits over reference words and character edits over outer-trimmed reference characters. Arrows show streaming before and after. After equals offline in every row.

| Group | Exact before → after | WER % | CER % |
|---|---|---|---|
| Hindi | 97 → 100 of 100 | 28.07 → 28.00 | 12.65 → 12.58 |
| Hinglish | 95 → 100 of 100 | 29.52 → 29.52 | 16.90 → 16.85 |
| Indian English | 90 → 100 of 100 | 38.20 → 38.05 | 18.62 → 18.58 |
| Under 4 s | 100 → 102 of 102 | 29.82 → 29.70 | 16.29 → 16.21 |
| 4–6 s inclusive | 92 → 99 of 99 | 29.93 → 29.86 | 14.95 → 14.82 |
| Above 6 s | 90 → 99 of 99 | 33.49 → 33.44 | 17.03 → 17.03 |
| All | 282 → 300 of 300 | 31.67 → 31.60 | 16.25 → 16.19 |

Between-mode token edits fell from 42 to zero. Streaming word errors fell from 1,391 to 1,388 over 4,392 reference words. Five recordings improved and two worsened. Character errors fell from 3,257 to 3,246 over 20,049 characters, with ten improved and five worse. On those worse clips the previous streaming output happened to be closer to the reference. Offline scores remained unchanged. Maximum absolute differences after correction were 9.54 × 10⁻⁷ for features, 4.77 × 10⁻⁷ for CMVN and embeddings, and 4.18 × 10⁻⁶ or less for encoder output.

## Regression checks and integrity

- The 300-clip replay used 5,120-sample packets and an empty final flush. It checked cached progress, retained PCM, feature indices and coverage, CMVN inputs, embedding lengths and encoder steps. The [frame comparisons](../reports/model2_v5_streaming_parity/frame_comparison.json) record exclusive window endpoints and maximum absolute differences. Floating-point activations can differ even with identical decoded tokens.
- All 18 failures and both separate historical clips also matched with 997-sample packets and a single final push. The continuous 224.396-second concatenation of 36 recordings gave identical 1,567-token sequences and 5,608 encoder steps with 5,120- and 13,031-sample packets. This stress comparison checks packet invariance across streaming runs.
- 54 selected tests passed, including window endpoints, partial scale and cache behavior, interleaved streams, empty inputs, repeated finalization, full blocks and chunk causality. Nine unrelated tests were deselected. PyTorch emitted a TypedStorage deprecation warning. The installed pytest failed at startup on an uninitialized NodeId cache. The local test_runner.py initializes that field in the test process only. From the repository root, set PYTHONPATH to the root and use the .venv310gpu interpreter to run reports/model2_v5_streaming_parity/test_runner.py.
- The [integrity record](../reports/model2_v5_streaming_parity/checkpoint_integrity.json) verifies SHA-256 for both sources, the average and tokenizer before and after. The average hash is `bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a`. Strict reload preserved all state tensors and 16,256,669 parameters. No training, checkpoint writes, data changes, decoder changes or microphone application work occurred.

See [paired scores](../reports/model2_v5_streaming_parity/final_comparison.csv) and [regression metrics](../reports/model2_v5_streaming_parity/regression_metrics.json). Timing under concurrent instrumentation is diagnostic only. Stop here pending separate approval for microphone compatibility and live testing.
