# Matched continuation from update 36,450

The [private Kaggle job](https://www.kaggle.com/code/srashtiagrawal0810/stt60db-v5-match36450) runs 50 optimizer updates per arm. [Status journal](../reports/phase1/watch_matched.jsonl) · [Private input digest](../reports/phase1/matched_input.json).

## Starting point

The original 36,450 checkpoint and optimizer hashes match the saved restore event. The loader restores model weights, ScaledAdam, Eden, scaler and the original rank-zero adaptive state. The learning rate read at restoration was 0.0144243362. The cumulative exposure was 2,740.628 hours. The original GPU random generator representation was incompatible with the local runtime. Both branches share a new deterministic seed schedule starting at 36,450, with the same seed per microbatch. This is a new paired comparison.

[FP32 development scores](../reports/phase1/candidate_36450.json) · [Averaged comparison](../reports/phase1/candidate_avg.json) · [Paired speaker intervals](../reports/phase1/paired_delta_36450.json)

| Panel | Clips | 36,450 WER / CER | Averaged WER / CER |
|---|---:|---:|---:|
| English | 473 | 33.72 / 15.82 | 31.48 / 14.97 |
| Hinglish | 550 | 32.76 / 18.51 | 30.51 / 16.77 |
| Hindi | 691 | 28.02 / 12.68 | 25.43 / 11.07 |
| Supplementary English | 64 | 57.61 / 25.01 | 55.10 / 22.25 |

## Protocol

The same 2,400 speech IDs, transcript targets, lengths and order are used in both arms. These IDs exclude the previous 12,000-example continuation set. Prior V4 exposure is possible. There are 16 examples per language per update, 12 microbatches of four. Each branch sees 4.127 hours. Exactly 240 waveforms differ, 80 per language including 20 natural fast examples. Audio reconstruction and per-recording hashes were checked locally. Inputs are private, and the job has internet disabled.

Use one process per GPU if two are available or a sequential run otherwise. Preserve checkpoints every ten updates. Check that the two logs agree on step, learning rate and speech duration. Use paired WER and CER differences on identical inputs. The [stress test](../scripts/v5_matched_stress.py) uses 100 development recordings per language under five conditions. Traffic and cafeteria backgrounds are evaluation-only at 10 dB. Speed uses FFmpeg atempo 1.25. The combined condition is fast speech with cafeteria noise. These are offline FP32 replays, not microphone or deployment measurements. The 300-clip set overlaps the larger development panel. Speaker intervals are descriptive and unadjusted for multiple comparisons.

Use the clean arm as the comparator for Noise V2, and check both against the current average before considering promotion. No automatic promotion or further training.

## Completed comparison

Both branches finished on two Kaggle Tesla T4 GPUs. All 50 paired updates matched in learning rate and audio duration. The watcher verified the index against the run log and all ten checkpoint hashes. The scores below use the two endpoints. Each cell gives WER / CER in percent.

| Panel | Current average | 36,450 | Clean 36,500 | Noise V2 36,500 |
|---|---:|---:|---:|---:|
| English | 31.48 / 14.97 | 33.72 / 15.82 | 33.90 / 15.48 | 34.35 / 15.24 |
| Hinglish | 30.51 / 16.77 | 32.76 / 18.51 | 31.46 / 17.29 | 31.90 / 17.56 |
| Hindi | 25.43 / 11.07 | 28.02 / 12.68 | 26.01 / 11.99 | 26.66 / 12.39 |
| Supplementary English | 55.10 / 22.25 | 57.61 / 25.01 | 57.93 / 26.20 | 58.71 / 25.47 |

### Stress replay

| Panel | Current average | 36,450 | Clean 36,500 | Noise V2 36,500 |
|---|---:|---:|---:|---:|
| Original English | 38.05 / 18.58 | 40.54 / 19.90 | 39.03 / 18.93 | 39.71 / 18.88 |
| Original Hinglish | 29.52 / 16.85 | 31.72 / 18.36 | 30.53 / 17.39 | 31.25 / 17.74 |
| Original Hindi | 28.00 / 12.58 | 30.44 / 14.38 | 27.93 / 13.26 | 28.36 / 13.89 |
| Traffic English | 42.59 / 22.52 | 46.22 / 25.26 | 44.48 / 23.35 | 45.39 / 23.77 |
| Traffic Hinglish | 35.54 / 21.09 | 38.76 / 23.40 | 38.16 / 22.10 | 38.16 / 22.24 |
| Traffic Hindi | 32.16 / 15.59 | 35.53 / 18.05 | 33.02 / 17.37 | 33.60 / 17.69 |
| Cafeteria English | 51.36 / 29.90 | 55.82 / 32.26 | 54.39 / 32.72 | 55.67 / 32.00 |
| Cafeteria Hinglish | 40.25 / 25.66 | 43.65 / 28.26 | 43.35 / 27.24 | 42.81 / 27.29 |
| Cafeteria Hindi | 36.76 / 20.25 | 39.48 / 21.95 | 38.48 / 21.18 | 38.84 / 21.79 |
| Fast English | 41.98 / 21.06 | 45.46 / 22.57 | 43.95 / 21.88 | 45.16 / 21.71 |
| Fast Hinglish | 32.98 / 18.92 | 35.06 / 20.97 | 34.17 / 19.91 | 35.84 / 20.16 |
| Fast Hindi | 29.43 / 13.57 | 31.08 / 14.67 | 29.94 / 14.42 | 29.94 / 14.82 |
| Fast cafeteria English | 55.45 / 32.96 | 59.00 / 35.45 | 58.17 / 34.48 | 57.87 / 34.77 |
| Fast cafeteria Hinglish | 42.46 / 27.46 | 46.99 / 31.41 | 46.27 / 29.73 | 47.70 / 30.07 |
| Fast cafeteria Hindi | 40.70 / 22.15 | 42.00 / 23.73 | 40.78 / 21.93 | 42.00 / 24.10 |

### Final word accuracy on development clips

| Language | Current average | 36,450 | Clean | Noise V2 |
|---|---:|---:|---:|---:|
| English | 60.04% | 58.14% | 56.03% | 56.03% |
| Hinglish | 68.36% | 71.45% | 76.73% | 76.55% |
| Hindi | 55.86% | 56.44% | 74.38% | 74.67% |

### Decision

Keep the current average. It had lower development WER and CER in every language and lower WER on every altered stress condition than both endpoints. Against clean training, Noise V2 improved WER on two of twelve altered conditions, tied on two and worsened on eight. Neither improvement excluded zero in the paired 95% speaker bootstrap. Fast Hinglish worsened by 1.67 percentage points (0.23 to 3.10). See the [stress intervals](../reports/phase1/matched_stress_deltas.json) and [development intervals](../reports/phase1/paired_delta_noise36500.json).

Both endpoints improved Hindi and Hinglish final-word accuracy over the average while English declined. Check the saved intermediate checkpoints for this tradeoff before further training. Repeat promising findings on live phone audio. A single 50-update comparison cannot establish what longer noise training would achieve.
