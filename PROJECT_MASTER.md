# Streaming ASR project
Read this file, RESEARCH_LOG.md, EXPERIMENT_TRACKER.md, MODEL_STATUS.md and NEXT_ACTION.md at session start.

Optimize accuracy first on Indian English, Hindi and Hinglish for Windows, mobile and servers. Keep latency measurable. Never deploy without approval. Preserve checkpoints, supplied labels and recordings. Whisper predictions are excluded from training and reference selection.

The Windows launcher uses src/streaming/live_v5.py with the hash-checked V5 average, 16,256,669 parameters and cp_test4_v1 (101 codepoint vocabulary entries). The causal Zipformer2 has 320 ms chunks, 2560 ms left context and 40 ms output spacing. Log-Mel uses 16 kHz, 25 ms windows, 10 ms hops, 80 bins and fixed normalization. V5Stream consumes 7440 initial samples then advances 5120. Greedy RNN-T allows five emissions per step. Existing V5 training combines RNN-T and 0.3 feasible CTC, with ScaledAdam and Eden.

The pinned model2_v5_train_manual_filtered.jsonl in data/manifests totals 314.831 h by n/16000 (122.846 en, 124.049 hi, 67.937 mixed). Do not equate that with 309.16 h or assume identical historical training exposure. Audio packs span C and D drives. Pilot input is reports/original_pilot.jsonl. Preserve raw_text, text and text_orig. J01 used supplied text directly with the existing tokenizer adapter.

Local RTX 3050 Laptop, 4 GiB VRAM. About 3.46 GB disk free at start. Recheck before new training. Use .venv310gpu/Scripts/python.exe. No external uploads.

## E01 completed 2026-12-23
Artifacts in reports/E01. Scripts e01_noise, e01_train, e01_cache, e01_eval, e01_stream, e01_probe, e01_scores and e01_verify under scripts. Run with .venv310gpu/Scripts/python except the standard-library download. Existing checkpoints are exclusive-create. Preserve the folder and use a separate output directory for new work. DEMAND attribution and licensing discrepancy documented in reports/E01/ATTRIBUTION.txt. Keep artifacts local. Checkpoint SHA-256 unchanged.
E02 completed. Retain V5. See reports/E02/scores.csv and interference.json. No production changes.

## E03–E05 · 23 December 2026
Read reports/E03/DECISION.md and reports/E05/PLAN.md. V5 production remains unchanged. The opt-in CPU streaming candidate uses scripts/e03_stream_beam.py, with whole-hypothesis revision. Use scripts/e03_beam_wav.py on a WAV file. The new evaluation baseline is V5 beam width four. The actual production baseline remains V5 greedy. Keep local experiment outputs private. No Whisper labels.

## E05 executed · 23 December 2026
Both arms finished 256 updates. Production V5 and the width-four experimental beam baseline remain unchanged. Use reports/E05/RESULTS.md for the decision, paired.csv for estimates, hashes.json for checkpoint identities and learning.csv for training and validation measurements. The reserved panel has now been scored. Preserve the panel and all eight checkpoints. Use a fresh confirmation panel for future release decisions.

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
