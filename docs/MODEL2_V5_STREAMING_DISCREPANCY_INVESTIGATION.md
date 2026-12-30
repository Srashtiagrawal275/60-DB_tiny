# Model 2 V5 | Streaming discrepancy investigation

**Decision. The frozen streaming engine is fast and stable enough for a supervised, non-actioning microphone diagnostic once a compatible interface is approved. It is not live-qualified or ready for production.** I reproduced both original discrepancies. In the expanded replay, 282/300 transcripts matched exactly. Five clips gained a word error, two lost one, and 293 had unchanged word error counts. The mismatch is reproducible even though aggregate WER changed by only +0.068 percentage points.

|Qualification item|Result|
|---|---|
|Checkpoint identity, preset and strict load|Passed|
|Frame counts, sampled cache checks and packetization|Passed within tested scope|
|Original mismatches|Both reproduced and localized to the final encoder block|
|Exact offline equivalence|Failed on 18/300 additional real recordings|
|Real-time compute on the tested machine|Passed for prerecorded replay|
|Existing microphone application compatibility|Failed at checkpoint load|
|Microphone performance, device behavior and live transcript quality|Untested|

Averaged checkpoint [model2_v5_avg_36200_36450_50_50.ckpt](../reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt), SHA-256 bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a. Both source checkpoint hashes and the tokenizer hash matched the prior integrity record before and after testing. The saved preset matched exactly, including context 8, 101 tokens and the frozen streaming geometry. [Machine-readable verification and metrics](../reports/model2_v5_streaming_qualification/streaming_metrics.json).

## What reproduced

I read the [previous qualification](MODEL2_V5_AVERAGED_CHECKPOINT_QUALIFICATION.md), its streaming metrics and saved CPU outputs. I used the exact single-clip packed PCM, not a fresh audio conversion. Both offline and streamed strings reproduced exactly, including the original disagreements. Both modes run on CPU FP32 with two PyTorch threads and the same codepoint tokenizer. Indices below start at zero.

|Measure|Hindi|Indian English|
|---|---|---|
|Recording|hi_indicvoices:hindi/valid-00000-of-00001.parquet:4948|en_cv27:common_voice_en_118980.mp3|
|PCM samples / seconds|217,776 / 13.611|81,024 / 5.064|
|Real features / subsampled / encoder steps|1,359 / 676 / 338|504 / 248 / 124|
|Full windows / residual samples|42 / 2,736|15 / 4,224|
|End analysis padding / final block size|64 samples / 4|16 samples / 8|
|Max common-feature / CMVN gap|9.54e−7 / 2.38e−7|4.77e−7 / 1.19e−7|
|Max embedding gap|3.28e−7|0.36770|
|Encoder max gap before / within last block|4.17e−7 / 0.09625|5.81e−7 / 0.04090|
|First different greedy decision|Step 336, ब vs blank|Step 120, i vs blank|
|First different output token / lengths|153, 155 vs 158|56, 57 vs 56|
|Offline → stream ending|तो बच → तो चाहिए|boy sai → boy sa|
|Reference ending|पुट्ठा और|the boy said|

Neither transcript is ground truth. Both Hindi endings disagree with the reference. English lost one more character. [Discrepancy table](../reports/model2_v5_streaming_qualification/discrepancy_analysis.csv) contains the full strings and input hashes. [Trace](../reports/model2_v5_streaming_qualification/trace.json) records chunk endpoints, cache fingerprints, step deviations and decoder events as [step, within-step index, token ID, top-two logit margin].

### Earliest numerical and material differences

On shared feature frames the earliest nonzero difference was at feature 44 in both clips. The front end processes differently shaped tensors. Tiny differences were also present from embedding and encoder index zero. Absolute differences on the complete encoder prefix stayed below 6e−7. To separate these from larger changes, the trace records the first per-step maximum above 0.001. This threshold is a diagnostic convention. The causal checks below depend on the actual output IDs, not the threshold.

**Hindi.** The final partial analysis window increased the residual Mel count from 15 to 16, but the front convolution produced four frames either way. With the same cached history the embedding change from that extra context was exactly zero. The first large encoder difference was at 336. In the first encoder convolution, unscaled chunk and causal outputs agreed within 2.39e−6 and 4.77e−6. Offline uses learned edge scaling for a padded 16-frame block. Streaming uses the actual four-frame length. The first post-scale gap reached 8.639. With identical convolution inputs and history the scale term explained that layer's difference to within 9.54e−7. The decoder chose ब offline and blank in streaming with top-two margins 0.541 and 1.416. At 337 streaming emitted five symbols, reaching the unchanged cap. The evidence isolates the discrepancy to the encoder path, with partial-block scaling the first demonstrated large difference. Individual later layers were not separately ablated.

**English.** The extra partial analysis frame increased the residual Mel count from 24 to 25 and convolution outputs from eight to nine. The ninth supplied right context to ConvNeXt. It did not add a valid output step. The first material embedding difference is index 245 of 248. A same-history component replay with real windows alone matched offline embeddings within 3.13e−7. Including partial-window context reproduced streamed embeddings exactly. The last encoder block starts at 120 and can mix its positions, so its first output already differed. Offline i won by 0.029, while streaming blank won by 0.133. There is a second, independent encoder effect. With identical input the first depthwise layer showed a 10.868 gap explained by the 16-versus-eight edge scaling to within 2.03e−6.

### Controlled inference probes

[Isolation results](../reports/model2_v5_streaming_qualification/isolation.json) compare captured embeddings through the two existing encoder entry points, always with an identical fresh greedy decoder. No implementation was patched.

|Embedding → encoder|Hindi ending|English ending|
|---|---|---|
|Offline → offline|बच|sai|
|Offline → streaming|चाहिए|sa|
|Streaming → offline|बच|sa|
|Streaming → streaming|चाहिए|sa|

In English either path change was sufficient to flip the marginal token. A front-end-only fix cannot be assumed sufficient. In both clips, exchanging just the final encoder block between the recorded encoder sequences transferred the ending in both directions. Replaying each complete encoder sequence in one greedy call reproduced its original IDs. This rules out incremental decoder state as the necessary explanation for these two cases. The result does not establish one universal cause for every transcript difference.

### Implementation checks

* [Features](../src/audio/features.py) use non-centered 400-sample windows, 160-sample hops and 80 Mel bands. Both paths use the same CMVN buffers. The [stream adapter](../src/streaming/v5_r1.py) consumes 7,440 samples per full window and advances 5,120 samples. The intended overlap is 2,320 samples. The 45 feature frames include 13 lookahead hops beyond the 32-hop advance. The full initial waveform window is 465 ms, with the first possible output at the second complete 320 ms packet.
* [Model geometry](../src/models/zipformer2/asr_model.py) uses 16 subsampled frames per chunk and 128 left-context frames at 20 ms, or 2.56 s. The offline mask retains eight prior chunks. The streaming mask excludes unfilled history. For each original discrepancy, all completed-window encoder-cache fingerprints matched across 5,120- and 997-sample input packets. The retained waveform exactly matched the unconsumed suffix and the processed-frame counter advanced correctly. Offline has no equivalent serialized cache. Comparisons therefore used aligned outputs and cross-packet state checks.
* [Subsampling](../src/models/zipformer2/subsampling.py) retains three left-context positions for ConvNeXt. The adapter pads a partial analysis frame at finalization. Valid length still uses real-frame counts. [Chunk convolution](../src/models/zipformer2/scaling.py) uses the nominal chunk width in forward and actual sequence length in streaming_forward. This is a semantic difference in learned right-edge weights, not just float rounding.
* Each independent recording starts with a new V5Stream and blank-initialized predictor. Greedy decoding keeps the same eight-symbol context and five-symbol maximum per encoder step. No separate EOS token is injected. The explicit final call drains only valid remaining steps, closes the stream and clears the waveform buffer. A packet-size change or resetting state did not resolve the two mismatches.

## Expanded prerecorded evaluation

The panel contains 300 Vaani clips, 251 speaker IDs, 1,592.86 seconds (26.55 minutes) and 39,185 encoder steps per mode. These are natural recordings from the earlier offline qualification, excluding its 36 Vaani streaming probes. The original two failures are separate. Per language, take 34 clips below four seconds, 33 from four to six seconds inclusive and 33 above six seconds. Split each duration-sorted pool into equal-count groups, preferring less represented speakers within each group and breaking ties by seeded ID hash. The panel tests mode agreement across lengths, not generalization to another population.

Each clip used identical PCM in both modes, single-utterance inference, unmodified stored evaluation references and greedy decoding. WER and CER pool edit counts over reference words and outer-trimmed characters, respectively. Exact token IDs and transcript agreement were identical as counts. [All 300 paired comparisons](../reports/model2_v5_streaming_qualification/offline_streaming_comparison.csv) include output tokens, first differing index (−1 if identical), text, edit counts and timings.

|Group|Exact|WER offline → stream %|CER offline → stream %|Token edits|Stream RTF|
|---|---:|---|---|---:|---:|
|Hindi|97/100|28.00 → 28.07|12.58 → 12.65|7|0.176|
|Hinglish|95/100|29.52 → 29.52|16.85 → 16.90|15|0.182|
|Indian English|90/100|38.05 → 38.20|18.58 → 18.62|20|0.174|
|Short|100/102|29.70 → 29.82|16.21 → 16.29|7|0.173|
|Medium|92/99|29.86 → 29.93|14.82 → 14.95|15|0.183|
|Long|90/99|33.44 → 33.49|17.03 → 17.03|20|0.175|
|All|282/300|31.60 → 31.67|16.19 → 16.25|42|0.177|

Offline emitted 19,423 tokens and streaming emitted 19,438. The 42 between-mode token edits are not 42 additional reference errors. Word edits went from 1,388 to 1,391 and character edits from 3,246 to 3,257. Every mismatch reproduced with both 997-sample packets and a single final push. In all 18, tokens emitted before flushing formed an exact prefix of the offline result. This localizes the visible difference to finalization. It does not prove a drop in microphone data or an incorrect cache. Three differences occurred among 23 recordings ending on a full 16-frame boundary. Testing only shortened blocks would miss these cases.

### Latency and stability

Warm CPU replay with 5,120-sample pushes and an explicit empty final push. All 300 produced a partial. None of the measured regular pushes exceeded 320 ms. Throughput was 5.65 audio seconds per compute second. Offline RTF was 0.063. Stream RTF includes state setup, pushes and flush, excludes disk reads and audio capture. Other diagnostics ran on the same host, so these are indicative measurements.

|Metric|Median|p95|
|---|---:|---:|
|First nonempty partial from audio start|693 ms|1,012 ms|
|Final flush compute|48.6 ms|93.7 ms|
|Audio end to final including last packet|91.3 ms|137.6 ms|
|Per-recording streaming RTF|0.163|0.239|

Arrival times were simulated from actual PCM lengths with measured processing times and queue carryover. These are not wall-clock microphone measurements. The earlier 224-second concatenated replay was reviewed but not counted as another recording. No natural extended live session was tested.

### Additional isolation and unresolved questions

[Crossed-path probes](../reports/model2_v5_streaming_qualification/crossed_paths.csv) on the 18 new disagreements reproduced the original endpoints. With identical decoders, switching the encoder alone reproduced the streaming text in 10 cases where switching only the embedding did not. In six the reverse held, including all three full-boundary disagreements. Either change independently reproduced one further case. In the remaining English clip (Manipur, ending 162_9323.wav), encoder-only produced a third result and embedding-only retained the offline string. The precise internal interaction is unresolved. These counts describe path-level sufficiency for each observed result, without asserting a unique faulty layer in every clip.

## Microphone status and approval gate

**Live microphone qualification was not performed.** The Gradio controls in [demo_ui.py](../scripts/demo_ui.py) and [demo_ui_v4.py](../scripts/demo_ui_v4.py) accept recorded audio then call offline transcription. The V4 UI also hard-codes earlier checkpoints. A direct CPU smoke test of their shared loader on the verified averaged file failed with KeyError 'config'. It expects meta.config and state.update. The inference-only artifact carries meta.preset and the embedded tokenizer, without training state. No microphone was opened. No microphone report was created. Real capture permissions, buffering, speech quality, pauses, noise, fast speech, code switching and sustained live use in all three languages remain untested.

**Proposed work after approval only**

1. Define offline parity as the reference or explicitly approve a different final-context policy. Test a shared final-window convention and fixed nominal per-stack convolution edge scaling for partial blocks. Keep real-frame counts, cache history, tokenizer, decoder limits and frozen chunk geometry unchanged. In a separate approved change, test each difference alone and together. Compare both original recordings, partial-length residues, multiple packet sizes and all 300 recordings. Verify transcript agreement, WER/CER, latency and frame accounting. Do not switch output policy solely to improve agreement if reference accuracy degrades.
2. Add an inference-only loading path that verifies the hash, builds from meta.preset and validates tokenizer identity without inventing a training step. Wire the existing local microphone control to incremental audio callbacks, a stateful 16 kHz mono resampler and one V5Stream per session. Provide explicit start, stop, one flush and reset. Show provisional text separately from final text. Log timings and dropped samples without retaining raw audio by default.
3. Once approved, conduct a supervised local test with consenting Hindi, Hinglish and Indian English speakers. Include short commands, continuous sentences, within-sentence and long pauses, fast speech, ordinary background noise, language switches and independent back-to-back sessions. Measure wall-clock capture-to-partial and end-to-final latency, packet gaps, real-time factor, cache isolation and both modes against verified speech references. Record device and room details. Keep this out of production and do not use transcripts for actions.

No training, model changes, tokenizer changes, dataset edits, checkpoint rewrites or application fixes were made. All diagnostics operate on prerecorded inputs. Wait for approval before implementing either change.
