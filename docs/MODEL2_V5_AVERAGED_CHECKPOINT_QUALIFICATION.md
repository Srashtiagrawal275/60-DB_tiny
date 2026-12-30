# Model 2 V5 | Qualification of the 50/50 inference checkpoint

## Decision

**Pass for an internal offline shadow test. Hold user-facing streaming deployment.** The average improved every target language on previously unused Vaani recordings. It also inserted more words in each language. Streaming ran faster than real time, preserved frame counts and produced stable results across packet sizes. Two final transcripts differed from offline greedy output. No model was deployed or trained.

[Qualification folder](../reports/model2_v5_averaged_qualification/) · [Inference checkpoint](../reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt) · [Summary](../reports/model2_v5_averaged_qualification/summary.json)

## 1. Preservation passed

The [interpolation report](../reports/model2_v5_interpolation/report.md), blend procedure, 40 score rows, 60 uncertainty rows and 11,620 paired rows establish the selected ratio. The previous 41.07% target WER was a development score. The ratio was fixed before this new evaluation.

|Artifact|SHA-256|
|---|---|
|experiments/v5/init/u036200_ctx8.ckpt|6cc41297297801ce9b9dd7b70caddfd75a38ce2c6414a12e48784a8cdef56614|
|reports/model2_v5_pilot250/kaggle/model2_v5_p250_u036450.ckpt|d0e17d3f7ac8fd12dad9e0f45bff83e3074954db2ee427aa52b3d20f0ceda497|
|model2_v5_avg_36200_36450_50_50.ckpt|bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a|

The second source digest is recorded verbatim in checkpoint_integrity.json. Both source digests were verified before and after evaluation.

Reproduced CPU torch.lerp(base, pilot, 0.5) on named parameters. All buffers were identical and copied from the baseline. The new 65,245,251-byte file was opened exclusively. It contains model, meta and tokenizer, without resumable training state. Reloaded with weights_only=True and strict state loading. Every tensor was bit-identical. Encoder output and greedy IDs matched the in-memory blend exactly on three clips per language. The larger paired run used the reloaded artifact.

Causal Zipformer2, 80 Mel features, six two-layer stacks, context 8, 256-wide predictor and joiner. Tokenizer cp_test4 version 1, codepoint mode, tn-v1, 101 entries. [Full preset, hashes and comparison IDs](../reports/model2_v5_averaged_qualification/checkpoint_integrity.json).

## 2. Real-recording panel and exclusions

**Primary panel** uses the previously unscored V5 Vaani validation index. The earlier readiness audit documented missing packed offsets. The eight private dev shards were retrieved at revision 7f0f00dfa351ebb6d64376111121940b2fab3d08. Each shard matched its Git LFS SHA-256. All IDs, stored text, original text, language, source, speaker and PCM lengths were checked against the local index. The [Vaani transcription dataset](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part) has [documented human transcription and quality review](https://neurips.cc/media/neurips-2026/Slides/139409.pdf#page=6). This is corpus-level provenance. No individual re-listening or per-clip reviewer sign-off was available. If individual verification is mandatory, that gate remains open.

Training and prior evaluation IDs, filename suffixes, group keys and exact stored references were screened through the V4/V5 and historical indexes listed in [overlap checks](../reports/model2_v5_averaged_qualification/overlap.json). No known speaker or ID matches for Vaani. The 1,732 distinct decoded PCM digests did not intersect the existing V5 audio audit. An additional exact-text screen left 1,714 recordings. No original rows were removed or changed. Checks cannot detect an individual using another ID or every re-encoded duplicate. [Additional historical pools](../reports/model2_v5_averaged_qualification/other_indexes.json) were checked separately.

|Language|Clips|Hours|Speaker IDs|States|Words/s p10–p90|
|---|---:|---:|---:|---:|---|
|Hindi|691|0.887|202|19|1.97–3.66|
|Hinglish|550|0.936|161|18|2.21–3.95|
|Indian English|473|0.591|54|13|See coverage note|

Total 2.414 h, 416 distinct group IDs. Geographic spread is a proxy for diversity. The full 537-clip English panel including Common Voice spans 1.80–3.31 words/s (p10–p90). Verified device, microphone, room, accent and sustained spontaneous dialogue coverage is missing. None of the language panels reaches a full hour. Generalization is supported on the measured speakers and sources only.

**Supplement.** 64 additional CV28 English clips from 47 IDs passed the initial checks, including ≥2 positive and zero negative votes and PCM SHA-256. These have broad India/South Asia labels and a future training role. Preserve their evaluation IDs before any future training decision. A broader audit found the speaker of common_voice_en_18212576.mp3 in an older V2 candidate pool under a different recording, without a match in the checked training runs. All 64 remain visible in the tables. Strict WER was 59.97 → 55.10% (CER 25.34 → 22.25%). The 63-clip sensitivity excluding that speaker gave 59.62 → 54.65% WER. This panel does not establish broad English coverage. Its source and screening limitations motivated separate reporting. No score-based record filtering occurred.

## 3. Paired offline evaluation passed on this panel

Same 16 kHz audio, 90-second batch budget, greedy RNN-T with five symbols per step. Strict scoring uses the original stored evaluation text field and verbatim predictions. It measures word edits over whitespace-delimited words and character edits over outer-trimmed strings. Raw annotations including non-speech tags are preserved separately in paired_scores.csv. The established reference_norm secondary calculation uses text_norm in memory on references only. No stored transcript was rewritten. Unicode NFC sensitivity also appears in summary.json. Intervals below are nominal paired speaker-cluster 95% percentile intervals, 10,000 draws, seed 36200, average minus baseline in percentage points.

|Language|Strict WER %|Δ WER pp [95% interval]|Strict CER %|Substitutions|Deletions|Insertions|Empty|
|---|---|---|---|---|---|---|---|
|Hindi|29.07 → 25.41|−3.66 [−4.35, −2.99]|13.26 → 11.08|2002 → 1832|405 → 246|117 → 128|0 → 0|
|Hinglish|33.60 → 30.53|−3.07 [−3.75, −2.40]|19.42 → 16.76|2591 → 2482|648 → 395|178 → 228|0 → 0|
|Indian English|36.08 → 31.57|−4.51 [−5.64, −3.39]|17.85 → 14.96|1501 → 1325|320 → 226|163 → 185|0 → 0|

The gain came from fewer substitutions and deletions. Insertions rose by 11 Hindi, 50 Hinglish and 22 English words. Paired strict CER intervals and speaker counts are in summary.json. Scores using the secondary reference mapping, WER / CER, were Hindi 28.10 / 13.01 → 24.34 / 10.80, Hinglish 32.45 / 19.13 → 29.29 / 16.45 and English 36.01 / 17.84 → 31.50 / 14.94.

|Primary WER by duration|Below 4 s|4 s and longer|
|---|---|---|
|Hindi|339 clips, 27.48 → 23.82|352 clips, 29.85 → 26.19|
|Hinglish|143 clips, 30.33 → 28.21|407 clips, 34.10 → 30.89|
|Indian English|212 clips, 30.41 → 25.69|261 clips, 38.64 → 34.23|

Short English deletions fell from 90 to 62. Insertions rose from 32 to 40. The WER change was −4.73 pp [−6.84, −2.59] across 36 speaker IDs. This supports the short-audio gain on new recordings, without identifying a training cause.

[Primary five duration bins](../reports/model2_v5_averaged_qualification/primary_breakdown.csv) · [All 1,778 paired recordings](../reports/model2_v5_averaged_qualification/paired_scores.csv) · [Speaker and source scores](../reports/model2_v5_averaged_qualification/speaker_scores.csv) · [Duration including supplement](../reports/model2_v5_averaged_qualification/duration_scores.csv). Filter sources beginning with vaani for primary results.

## 4. Streaming qualification is partial

Frozen src/streaming/v5_r1.py. 32 feature hops advance 5,120 samples or 320 ms. Attention uses 128 subsampled frames at 20 ms (2.56 s). The model requires 45 feature frames including 13 extra hops (130 ms). Non-centered feature extraction needs 7,440 waveform samples (465 ms) to process the first full window. With discrete 320 ms packets the second packet is the earliest full-window opportunity.

* **Passed** 17 boundary lengths including empty, subwindow, 7,439–7,441 and 12,559–12,561 samples. Repeated flush was rejected. Sample accounting, rolling PCM remainder, processed-cache counter, expected encoder frame counts and accumulated output IDs were checked. No duplicate or missing frames detected in these checks.
* **Passed** 36 duration-spread development recordings, 12 per language. Two packet sizes (5,120 and 997 samples) gave identical CPU output. CPU/GPU matched 36/36. All produced partial hypotheses and completed. Replaying the first recording after others matched. A separate 36-recording Vaani panel also matched 36/36 for packetized versus single-call finalization. Nine interleaved streams matched isolated outputs. No state leakage observed.
* **Failed exact parity** on 2/36 development recordings. Hindi valid-00000-of-00001.parquet:4948 and English common_voice_en_118980.mp3 differed near the end. Both had correct output frame totals. On new Vaani clips 36/36 agreed, giving 70/72 across the two diagnostic panels. This does not prove identical behavior on arbitrary inputs.
* **Stress pass within scope** on a 224.396-second CPU concatenation with 5,608 output frames and 352 partial-producing pushes. RTF 0.177. Two packetizations agreed. It is a constructed stress stream, not a continuous natural conversation or a long soak test.

### Timing and memory

Warm, batch-one PyTorch, two CPU threads and RTX 3050 Laptop GPU. First partial means first nonempty emitted token list. End-to-end timings below reconstruct packet arrival and processing queues for prerecorded PCM, including final short packet processing and flush. They exclude microphone capture, endpoint detection, transport, UI and cold start. A separate paced CPU replay used wall-clock arrivals for six Vaani clips. All six completed with exact offline matches. Median first partial was 696 ms and median latency after audio ended was 102 ms.

|36 development clips, 224.396 s|CPU|GPU|
|---|---:|---:|
|Real-time factor|0.159|0.265|
|Audio seconds per compute second|6.31|3.78|
|First partial median / p95|1.01 / 1.81 s|1.04 / 1.88 s|
|Start to final median / p95|5.14 / 14.94 s|5.20 / 15.01 s|
|After audio ends median / p95|89 / 109 ms|152 / 230 ms|
|Flush only median / p95|46 / 85 ms|86 / 168 ms|

Whole-process peak CPU working set was 1,109 MiB including libraries and benchmark data. GPU allocator peaked at 205.4 MiB allocated and 220 MiB reserved. This excludes driver memory. The 36 new Vaani clips (185.70 s) achieved CPU RTF 0.202, 4.96× throughput, 702 ms median first partial and 104 ms median latency after audio. These measurements describe this host. No target-phone or live microphone latency threshold was certified.

[Streaming metrics](../reports/model2_v5_averaged_qualification/streaming_metrics.json) · [Independent replay](../reports/model2_v5_averaged_qualification/new_stream.json) · [Paced replay](../reports/model2_v5_averaged_qualification/paced.json)

## 5. Decoder baseline

36 Vaani recordings, 12 per language selected by duration strata and stable ID hash, same input per decoder. Existing offline modified beam width 4 permits one symbol per encoder frame. Greedy permits five. This comparison therefore includes the search algorithm's symbol constraint. No external LM, token bonus or vocabulary change. Repetitions count adjacent identical hypothesis words, including potentially legitimate repeats.

|Greedy → beam|WER %|CER %|Missing words|Extra words|Adjacent repeats|
|---|---|---|---|---|---|
|Hindi|24.00 → 24.67|8.66 → 8.35|2 → 3|2 → 1|1 → 1|
|Hinglish|35.24 → 39.52|17.57 → 19.85|5 → 8|9 → 9|1 → 2|
|English|27.74 → 27.01|11.38 → 10.43|6 → 5|8 → 8|0 → 0|

Greedy versus beam CPU decoder latency median 44.1 versus 71.5 ms per recording, p95 93.6 versus 141.0 ms. Total offline RTF 0.078 versus 0.094. Separate process peaks 836.82 versus 849.64 MiB including the benchmark. Timing is indicative, without an isolated production load. Keep greedy. The [decoder comparison](../reports/model2_v5_averaged_qualification/decoder_comparison.json) is exploratory, not a full-panel or streaming beam result.

## 6. Release gates

1. Allow only controlled offline shadow comparison with review of insertion-heavy examples. No production release or user-facing streaming qualification.
2. Pending approval, reproduce both ending differences with aligned offline and streaming features, compare the final convolution context, encoder states and greedy decision sequence, then propose a narrowly scoped fix or parity tolerance. No implementation change was made.
3. Require a fresh live-device trial covering microphones, noise, pauses and prolonged natural speech. Keep these scored recordings out of future claims of unseen accuracy.
4. The evidence does not justify another training run specifically to repair this regression. Revisit training only after measuring residual errors against deployment requirements. Neither optimizer nor training settings were changed.
