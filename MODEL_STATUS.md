# Model status

Retain reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt. No deployment changes. Best among this session's candidates for original and accelerated WER. Five-epoch generalization remains unresolved.

| VAANI condition | Retained WER | Retained CER | J01 clean WER | J01 babble WER |
|---|---|---|---|---|
| Original |31.60|16.19|31.65|31.72|
| 1.25x |34.56|18.08|34.65|34.75|
| Cafe 10 dB |42.49|25.53|42.42|42.44|
| Traffic 10 dB |36.59|19.97|36.48|36.34|
| Fast cafe |45.81|27.79|45.77|45.97|

Original WER by language is 38.05 English, 28.00 Hindi and 29.52 Hinglish. Original means no injected noise. Training ID and group disjointness was checked against the pinned manifest. Corpus labels have not been independently human verified. The development panel is reused. It cannot establish blind test performance.

CPU baseline RTF 0.169, median first partial after 480 ms of input and median flush 68.8 ms. All three models matched offline tokens on 12/12 each. No on-device phone or real-time microphone validation in this trial.

## E01
Retain unchanged averaged V5. The smaller group-separated E01 panel differs from the earlier 300. Baseline 30.943% WER original, 32.700 natural fast, 40.582 pooled noise. No broad gain. Experimental state dictionaries in reports/E01/enc0_16.pt, enc25_96.pt and enc50_48.pt load only into encoder.encoders[-1]. Do not deploy. All four candidates matched CPU stream and offline tokens and GPU replay for 21 checks each. RTF 0.168 to 0.176 under concurrent workload. See reports/E01/stream_summary.json, scores.csv, integrity.json and loss_probe.json.
E02 retained as experimental only. Original 31.088, noise 40.269, competing 54.205, fast 33.080 WER. Offline replay only, no live qualification.

## Current decision · E03 and E04
Keep original V5 weights and production path. Best broadly supported CPU candidate is V5 with experimental streaming beam width four. WER original 29.96%, natural fast 32.32%, pooled noise 38.96%, competing 52.49%, separate sources 41.36%. Overall fast interval includes zero. Original Hinglish 30.19% versus greedy 29.91%. No universal improvement claim. E03-C and E04 experimental weights were not selected. E05 is prepared only. Full metrics in reports/E03/beam_scores.csv.

## E05 complete
Retain V5. On this different, 240-clip reserved panel, V5 beam original / fast / pooled noise WER was 40.58 / 40.90 / 52.25%. Repeat 192 scored 40.30 / 40.98 / 51.81%. Diverse 256 scored 40.44 / 41.15 / 51.45%. Neither met the acceptance gates. Diverse 256 had the best competing-speech WER (71.82% vs 74.62% for V5). Original English rose from 50.77% to 52.88%. The checkpoints contain final two encoder stacks, decoder and joiner only. Load with the frozen V5 average, using the same module order as scripts/e05_reserved.py.

## E06 frozen V5 diagnostics · supersedes planned clean continuation
See reports/E06/README.md, summary.txt and context.txt. No training or deployment. Convolution chunk handling alone cost 2.30 greedy WER points on 174 VAANI test clips at fixed attention. Experimental full-context endpoint lowered beam WER 25.29 to 23.72 and E05 original 40.58 to 39.09, but fast results disagree and CPU finalization is slow. Keep V5. No single explanation for residual substitutions.

## E10 completed — retain fixed 16/128 and unchanged V5
The 256-update dynamic pilot used E05 diverse foregrounds and its verified fixed control. E05 reserved diagnostic replay, 240 clips, 171 groups, three conditions. Both trained endpoints scored 55.00% WER versus V5 56.05%. Dynamic minus fixed 0.00 points [−0.33, +0.32]. Original English was 52.17% versus V5 50.77%, and pooled deletions 8.68% versus 6.61%. Fast English has only two clips. Do not promote or extend this schedule based on these data. See reports/E10/results.md, README.md and scores.csv. Preserve all checkpoints. Experiment-local Swoosh guard recovered update 105 with unchanged forward values. Production hashes verified.

Next isolate competing-speech share at fixed 16/128 using reports/E09_language/candidate.jsonl against E05 diverse, with a separate runner, preflight, matched endpoint and the original English and deletion guardrails in reports/TINYASR_BENCHMARK/next_experiments.md.

## E11 — Keep V5. No local architecture change passed.
See reports/E11/README.md and scores.csv. E05 original replay using cached chunked encoder outputs, greedy WER. V5 42.85%, joiner control 42.60%, extra acoustic processing 43.41%, added LSTM 42.62%. Separate frozen-encoder linear CTC probes favored characters after 24 epochs. No evidence for a drop-in subword replacement. Full encoder scaling and end-to-end subword training remain untested.

Next prioritize the original English substitution gap. Compare matched original CV27 India and VAANI English using frozen V5, controlling duration and speed, with speaker-group intervals and original reference checks before spending on wider model training. E09 noise-only changes remain deferred.

## V6 preview — separate from V5
See reports/V6/README.md, smoke.json, preflight.json, inputs.json, pack_test.json and yodas.json. 44,999,782 parameters, 1,024 subwords, 15 layers, gated recurrent predictor. GPU gradient and boundary checks passed. Mixed INT4/INT8/FP32 storage prototype tested with initialization only. No trained V6 accuracy result. 3,072 original foregrounds ready. YODAS blocked from labels because provenance is unverified. Next prepare matched end-to-end character and subword learning curves with a validation split and checkpoint storage budget. Production V5 remains unchanged.
