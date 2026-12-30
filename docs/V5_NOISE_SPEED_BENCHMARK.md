# V5 noise and speech rate decision · 22 December 2026

**Recommendation** — Start with a controlled noise fine-tuning pilot against a matched continuation without augmentation. The larger test supports a speed pilot too. Keep the corrected encoder and the unmodified model as the rollback baseline. No training or hosted changes were made.

## Paired CPU ONNX benchmark

The 300 original clips have 4,392 reference words and 251 distinct group IDs. Each language has 100 clips. Baseline word errors come from the saved Python outputs already matched by the revised ONNX graph on all 300 clips. The other 900 inferences ran locally with the revised FP32 graph, Python LogMel, and greedy decoding. The same words and scoring rule apply in each condition.

| Word error rate | Original | 10 dB noise | 1.25x tempo | Both |
|---|---:|---:|---:|---:|
| English | 38.05% | 61.88% | 41.98% | 65.81% |
| Hindi | 28.00% | 45.87% | 29.43% | 46.66% |
| Hinglish | 29.52% | 47.41% | 32.98% | 52.00% |
| Pooled | 31.60% | 51.28% | 34.56% | 54.46% |

Adding white noise led to 864 extra word errors and worsened 237 of 300 clips. Faster playback alone added 130 errors and worsened 120 clips. Combining both added 1,004 errors. Using 5,000 paired bootstrap resamples by group, the estimated 95% intervals for increases in percentage points are 17.79–21.56 for noise, 1.79–4.12 for tempo and 20.69–25.02 for both. Hindi tempo alone remains uncertain (−0.49 to +3.21).

These conditions use seeded Gaussian noise at nominal whole-clip RMS SNR and FFmpeg atempo. The original recordings have varying backgrounds. SNR is relative to the original waveform including pauses. Tempo processing can introduce artifacts. On the original clips, comparing the fastest and slowest 25 within each language by reference words per second did not show a consistent penalty. That comparison mixes speakers, pauses and content. Record matched natural fast and normal speech on phones before extrapolating to everyday speech. The 300-clip panel is development data and should stay out of training.

## Training audit and next experiment

The [V4 configuration](../configs/v4_full.yaml) and [training decision](V4_DATA_DECISION.md) show the 36,200-update base used no deliberate augmentation. The [V5 pilot](../scripts/v5_p250_device.py) feeds collated audio directly into LogMel. Older experimental settings elsewhere do not establish that this checkpoint learned noise robustness. The [earlier augmented pilot](../configs/v4_pilot_aug.yaml) combined speed, spectral masking, channel effects and noise and stopped early. Its slower loss reduction cannot isolate any single effect.

1. Score a verified trainable parent and the deployed average separately. Keep the average for inference. Confirm consistent tokenizer, optimizer, scheduler, training IDs and speaker separation.
2. Run a 250-update control and a 250-update noise-only pilot with the same seed, training order, audio budget and optimizer. On a proposed 30% of examples mix licensed fan, road and cafe backgrounds at 10–25 dB active-speech SNR. Use independent noise recordings in evaluation. Keep 70% unchanged. Perform mixing before feature extraction and monitor memory.
3. Score every 50 updates on fixed development slices. Compare against both the matched control and deployed model. Add a separate speed-only pilot using natural fast speech and moderate tempo variation. Combine only after the individual results are known.
4. Require at least 20% relative WER improvement at 10 dB (about 41.0% WER or lower here) with at most one percentage point regression in original audio per language. Repeat with a second seed and confirm gains on held-out real phone recordings before extending training. Track clean English substitutions, Hindi endings, Hinglish switches, noise-only insertions and latency.

[Per-clip counts](../reports/v5_noise/paired_300.csv) · [Intervals](../reports/v5_noise/summary_300.json) · [Benchmark](../hf_model2/benchmark_noise.py) · [Analysis](../hf_model2/summarize_noise.py)

## Chrome microphone processing check

The [simulated capture test](../hf_model2/noise_capture.js) fed three demo clips (one per language, 27 words total) through Chrome in a single continuous capture per setting. Each original and noisy segment had 750 ms margins on each side. The noisy versions used seeded approximate Gaussian noise at nominal 10 dB relative to the unpadded clip. The test scored each captured segment separately. No worklet gap was detected. Chrome reported all processing off for raw, suppression alone for noise mode, and suppression, automatic gain and echo cancellation for defaults.

| Word edits out of 27 | Original | Noisy |
|---|---:|---:|
| Raw | 2 | 9 |
| Suppression only | 3 | 13 |
| Browser defaults | 4 | 9 |

No mode improved on raw here. Keep the existing selector and raw baseline pending real-device testing. This small simulated sample cannot identify the best phone setting. [Capture results](../reports/v5_noise/mic_modes.json)

Run from the repository root with FFmpeg on PATH and the local model assets present.

~~~powershell
.venv310gpu\Scripts\python.exe hf_model2/benchmark_noise.py
.venv310gpu\Scripts\python.exe hf_model2/summarize_noise.py
node hf_model2/test_capture.js --noise
~~~
