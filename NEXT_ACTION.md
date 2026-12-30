# Next action

E06. Isolate whether injected noise contributes to the English and deletion regressions using one matched clean-only arm. No further E05 execution. Read reports/E05/RESULTS.md and keep E05 immutable.

Create a separate reports/E06 directory and runner using scripts/e05_train.py. Load the pinned E05 diverse.jsonl and original V5 average. Keep the full 3072-slot order including speakers, rate bins, optimizer, seed, objective and trainable layers. Bypass only the training mix operation. Leave validation noise and evaluation transforms unchanged. Save checkpoints every 64 updates under E06. Preflight the manifest equality, reference hashes, GPU memory, elapsed time and available storage. Then execute the clean-only 256-update arm. Contrast its fixed-step endpoint with E05 diverse_256.pt and V5 on identical width-four beam replay. Keep the earlier E05 panel as a development check only. Do not tune on its scores.

Prioritize original English WER, competing-speech WER and deletion rate, fast cafe CER and per-language generalization. Confirm any proposed winner on separate speakers with adequate true fast-speech coverage. Do not change production.

## E06 frozen V5 diagnostics · supersedes planned clean continuation
See reports/E06/README.md, summary.txt and context.txt. No training or deployment. Convolution chunk handling alone cost 2.30 greedy WER points on 174 VAANI test clips at fixed attention. Experimental full-context endpoint lowered beam WER 25.29 to 23.72 and E05 original 40.58 to 39.09, but fast results disagree and CPU finalization is slow. Keep V5. No single explanation for residual substitutions.

Next implement bounded convolution context in a separate evaluation wrapper around ChunkCausalDepthwiseConv1d. Hold V5 attention 16/128 and beam width four fixed. Replay 20 ms packets with 0, 80 and 160 ms total extra input, recomputing overlapping windows and committing only the original center chunk. Enforce end-to-end future input limits across all layers, test prefix invariance and exact zero-lookahead reproduction. Use E06 matched and E05 original/speech for development. Measure paired WER, CER, S/D/I, fast and language slices, p95 partial and endpoint delay and RTF. Reject if pooled gain below one point, any language or fast regression above 0.5 points or latency budget exceeded. No training pending this test. If successful validate on fresh speakers before considering weight updates.

## E09 — English language constraint decision

Reject both settings for promotion. Across the 108 main views V5 beam WER 55.75% fell to 51.21% with hard exclusion and 52.37% with soft bias. Deletions rose from 8.02% to 16.04% and 11.69% respectively. Both left original WER at 39.71%. English interference gains were inconclusive. Script choice accounts for part of the cross-language interference gap. It cannot explain the original English gap. See reports/E09_language/README.md and both scores.csv files. No production edits or training.

Next use the isolated candidate.jsonl with a separate matched E05 runner for the competing speech share test after audio and hardware preflight. Preserve E05 pins and check clean, fast, language and deletion regressions. See reports/TINYASR_BENCHMARK/next_experiments.md.

## E10 completed — retain fixed 16/128 and unchanged V5
The 256-update dynamic pilot used E05 diverse foregrounds and its verified fixed control. E05 reserved diagnostic replay, 240 clips, 171 groups, three conditions. Both trained endpoints scored 55.00% WER versus V5 56.05%. Dynamic minus fixed 0.00 points [−0.33, +0.32]. Original English was 52.17% versus V5 50.77%, and pooled deletions 8.68% versus 6.61%. Fast English has only two clips. Do not promote or extend this schedule based on these data. See reports/E10/results.md, README.md and scores.csv. Preserve all checkpoints. Experiment-local Swoosh guard recovered update 105 with unchanged forward values. Production hashes verified.

Next isolate competing-speech share at fixed 16/128 using reports/E09_language/candidate.jsonl against E05 diverse, with a separate runner, preflight, matched endpoint and the original English and deletion guardrails in reports/TINYASR_BENCHMARK/next_experiments.md.

## E11 — Keep V5. No local architecture change passed.
See reports/E11/README.md and scores.csv. E05 original replay using cached chunked encoder outputs, greedy WER. V5 42.85%, joiner control 42.60%, extra acoustic processing 43.41%, added LSTM 42.62%. Separate frozen-encoder linear CTC probes favored characters after 24 epochs. No evidence for a drop-in subword replacement. Full encoder scaling and end-to-end subword training remain untested.

Next prioritize the original English substitution gap. Compare matched original CV27 India and VAANI English using frozen V5, controlling duration and speed, with speaker-group intervals and original reference checks before spending on wider model training. E09 noise-only changes remain deferred.

## V6 preview — separate from V5
See reports/V6/README.md, smoke.json, preflight.json, inputs.json, pack_test.json and yodas.json. 44,999,782 parameters, 1,024 subwords, 15 layers, gated recurrent predictor. GPU gradient and boundary checks passed. Mixed INT4/INT8/FP32 storage prototype tested with initialization only. No trained V6 accuracy result. 3,072 original foregrounds ready. YODAS blocked from labels because provenance is unverified. Next prepare matched end-to-end character and subword learning curves with a validation split and checkpoint storage budget. Production V5 remains unchanged.
