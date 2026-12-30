# V5 follow-up checks · 22 December 2026

## 1. Padding in Python evaluation

The first measured divergence was in the ConvNeXt block inside the subsampling module. The earlier convolution output agreed exactly over valid frames on all 42 selected examples. ConvNeXt then saw extra right context for shorter items. Zeroing invalid convolution outputs reduced its largest valid-frame discrepancy to 0.00000477, yet 32 of 42 final encoder outputs still differed by more than 0.0001. This implicates additional length-sensitive operations downstream. The experiment does not establish the cause in each downstream layer.

The [evaluation change](../src/models/zipformer2/asr_model.py) groups equal feature lengths, trims input before encoding and pads the outputs back in the original order. This avoids padding inside the encoder during eager evaluation. It can reduce offline throughput when lengths vary widely. The training path, tracing, browser worker, decoder, weights and live hosting were left unchanged. The earlier offline behavior is available in the diagnostic path for reproduction. A first run used the prior result filename. Both versions were rerun or preserved separately, and the original path now contains the legacy results.

| Check | Outcome |
|---|---|
| Different transcripts between two padding extents | Previously 21/42, now 0/42 |
| Both corrected extents match the unpadded transcript | 42/42 |
| Mixed-duration panel, CPU | 300/300 token sequences match the single-clip baseline |
| Same panel, GPU FP32 with TF32 disabled | 300/300 match |
| Same panel, GPU defaults | 299/300 match |
| Regression suite | 72 passed, tiny overfit training test excluded, one PyTorch deprecation warning |

GPU clip 173 also differed alone when cuDNN TF32 was allowed, and matched with TF32 disabled. It had one additional character error and no additional word errors. Precision controls are local to the evaluation scripts. Use strict FP32 for benchmark comparisons. No claim of bitwise parity across device families.

[Layer measurements](../reports/v5_decoder_audit/layers.csv) · [Legacy](../reports/v5_decoder_audit/padding_legacy.csv) · [Corrected](../reports/v5_decoder_audit/padding_fixed.csv) · [CPU](../reports/v5_decoder_audit/batch_300_cpu.csv) · [FP32 GPU](../reports/v5_decoder_audit/batch_300_fp32.csv) · [Default GPU](../reports/v5_decoder_audit/batch_300_cuda.csv)

## 2. Updated development scores

| Panel | Recordings | Historical WER | Current WER | Current CER | Changed transcripts |
|---|---:|---:|---:|---:|---:|
| English | 473 | 31.57% | 31.48% | 14.97% | 43 |
| Hinglish | 550 | 30.53% | 30.51% | 16.77% | 26 |
| Hindi | 691 | 25.41% | 25.43% | 11.07% | 11 |
| Additional English | 64 | 55.10% | 55.10% | 22.25% | 2 |

The [fresh 1,778-clip replay](../reports/v5_decoder_audit/language_fixed.json) changed padding and GPU precision controls, so the 82 changed transcripts cannot each be attributed to padding alone. The main benefit is consistent scoring. Strict Hindi and Hinglish alignments now match **0 of 659** reference हैं instances. There are 594 direct substitutions to है. The historical run matched one. Training labels still need listening validation. These are scores against stored text. The previous [diagnostic](V5_HAIN_INVESTIGATION.md) retains its original settings.

## 3. Real background benchmark

Attribution — Joachim Thiemann, Nobutaka Ito and Emmanuel Vincent, [DEMAND, version 1.0](https://doi.org/10.5281/zenodo.1227121), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [download script](../scripts/v5_get_demand.py) verified the official archive checksums for STRAFFIC and PCAFETER. Channel one, 16 kHz, approximately five minutes per environment. Both are reserved for evaluation. The local metadata record is data/demand_eval/metadata.json. [MUSAN](https://openslr.org/17) is also listed under CC BY 4.0 and was not downloaded.

The [benchmark](../hf_model2/test_demand.py) uses the unchanged browser ONNX assets through CPU ONNX Runtime with Python feature extraction and greedy decoding. For each of 300 speech clips it uses one seeded segment per environment at 20, 10 and 5 dB. Subtract segment mean, scale to nominal SNR over the entire original waveform and reduce gain uniformly if necessary. This includes pauses and any original background. The 300 original outputs were reused after cross-checking the panel. Each environment is one recording with repeated or overlapping segments. These scores cannot characterize every traffic or cafeteria environment. They are not physical phone tests. Background-only windows are decoded separately and may contain intelligible bystanders.

| Condition | Overall WER | Overall CER | English WER | Hindi WER | Hinglish WER |
|---|---:|---:|---:|---:|---:|
| Original | 31.60 | 16.19 | 38.05 | 28.00 | 29.52 |
| Traffic 20 dB | 32.47 | 16.89 | 38.65 | 28.36 | 31.01 |
| Traffic 10 dB | 36.59 | 19.97 | 42.59 | 32.16 | 35.54 |
| Traffic 5 dB | 41.76 | 24.18 | 48.71 | 36.18 | 40.91 |
| Cafeteria 20 dB | 34.47 | 18.48 | 41.75 | 30.22 | 32.26 |
| Cafeteria 10 dB | 42.49 | 25.53 | 51.36 | 36.76 | 40.25 |
| Cafeteria 5 dB | 53.98 | 35.68 | 63.16 | 48.74 | 51.10 |

All scores are percentages. The overall 10 dB increase is 4.99 points for traffic and 10.89 for cafeteria. Both recordings generated zero decoded words in 30 separate ten-second windows per recording. This does not guarantee silence in continuous use or around intelligible competing voices. Prioritize independently sourced competing-speech examples and retain clean controls. Keep the earlier white-noise test separate.

[All WER and CER results](../reports/v5_noise/demand_summary.csv) · [Paired counts and offsets](../reports/v5_noise/demand.csv) · [Background-only results](../reports/v5_noise/demand_background.json)

## 4. Remaining work

The [phone check protocol](V5_PHONE_CHECKS.md) includes links to the private listening sets and an empty randomized trial sheet. Two native reviewers still need to verify what is audible. No human labels or phone measurements are claimed. IndicVoices-R recording-level overlap remains unverified because of gated access. Before training, separate noise for training from evaluation, verify the training source license and check audio provenance. The per-language target remains strictly below 10% WER.

Reproduction from the repository root with .venv310gpu and the existing audio packs

- scripts/v5_padding_layers.py, scripts/v5_padding_check.py --legacy and scripts/v5_padding_check.py
- scripts/v5_batch_panel.py with cpu, cuda and fp32 in separate runs, then scripts/v5_rescore_fixed.py
- scripts/v5_get_demand.py and hf_model2/test_demand.py
- scripts/v5_evaluation_review.py, scripts/v5_phone_trials.py on a new template location only and scripts/v5_phone_score.py with completed sheets

