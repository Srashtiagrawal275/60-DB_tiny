# Experiment tracker

2026-12-23. All trials use V5 average and VAANI panel hash ccce78202380703bead8a1a3f92e0d3e16eccd7a7b213e9d09ed575366717290 over ordered IDs, references and groups. Each condition reuses 300 clips. Scores in reports/v5_trials_summary.csv include 2000 paired group bootstrap draws. J01_vs_clean compares babble to clean training. Other deltas compare to B01_0. Data are development evidence only.

- B01. Test under-emission with blank offsets -0.5 and +0.5. Cafe WER 42.87 and 42.96 vs 42.49. Reject both.
- F01. Subtract positive per-channel running excess over training mean, 50 frame prior and gains 0.25 or 0.5. Cafe 42.65 and 43.28. Both regressed on original and fast. Reject.
- J01. Frozen V5 except joiner.encoder_proj, AdamW 0.0002, no decay, gradient clip 1, RNN-T only, 96 updates of eight, seed 36200. Matched control and 50 percent four-speaker mixtures at nominal 10 dB. Training durations 73 and 66 seconds, peak allocation 997325312 bytes. Stored projection weights in reports/J01_clean.pt and reports/J01_babble.pt. Cafe delta vs control +0.023 pp (95 percent interval -0.369 to +0.404). Traffic -0.137 pp (-0.500 to +0.240). Reject promotion. All five paired intervals include zero.
- J01 stream. Separate VAANI groups, 2 English, 5 Hindi, 5 mixed. 20 ms CPU unpaced replay. 65, 63 and 62 errors respectively for average, control and babble on 187 words. Too small for accuracy selection. Concurrent GPU evaluation can affect CPU measurements.

Reproduction from root with .venv310gpu/Scripts/python.exe uses scripts/v5_original_pilot.py then scripts/v5_joiner_pilot.py (exclusive checkpoint creation, use a fresh workspace for retraining). Run scripts/v5_blank_trial.py with no flag, --adapt or --joiner for B01, F01 or J01. Run scripts/v5_trial_scores.py for summaries and scripts/v5_trial_stream.py for streaming. Do not repeat unchanged trials.

## E01 completed 2026-12-23
Question was whether additional last-stack training improves V5 with 0, 25 or 50 percent noise. Base was 36200/36450 average. Seed 36200. Original pilot SHA-256 627059f1e8e0b9fee94e8312d1ff0f760fc845d0b161e78e42f0948a4054d6a9. Batch 8, AdamW 0.0002, zero weight decay, gradient norm cap 1, RNN-T loss, deterministic eval mode with gradients. Only encoder.encoders[-1] updated. Fresh optimizer for each arm. Training mixtures use separate restaurant, car, meeting, washing and two-speaker audio at nominal 10 to 19 dB. No Whisper labels.

Checkpoint every 16 updates by average of clean and competing-speaker validation losses on 36 recordings. Stop after two checks without a new best including baseline, or after the 768 clips. Compare best trained checkpoint against baseline even if worse. Clean selected 16 of 32, 25% selected 96 of 96, 50% selected 48 of 80. Elapsed training including checks about 334 seconds. Peak observed allocation 1.14 GB. Manifests include all steps through stop. Use the first 8 times selected steps for the chosen model. Original and pilot checkpoints preserved.

Comparison uses 180 VAANI development recordings, 60 per language, 156 groups disjoint from selection. Pre-existing development material, no blind test claim. Seven waveforms per utterance, 5040 decodes. Original audio may contain ambient noise. Natural fast is top 15 by reference words per full second per language. Accelerated cafe is ffmpeg atempo 1.25 with cafeteria at nominal 10 dB. Five noise conditions at 10 dB. Competing speech uses separate speech clips outside panel groups. Pooled noise excludes accelerated cafe. 5000 paired group bootstrap draws, seed 101, nominal intervals without multiplicity correction. See comparison.md and scores.csv in reports/E01.

Reject all for deployment. Pooled noisy WER differences vs V5 in percentage points with 95% intervals were clean -0.116 [-0.414,0.176], 25% +0.269 [-0.214,0.756], 50% -0.109 [-0.611,0.396]. Clean reduced accelerated cafe WER by 0.801 points. 50% reduced competing speech by 1.966 points but increased original Hinglish by 1.214 and accelerated cafe by 1.347. Do not continue this training schedule.
E02 | Frozen enc50 update 48. Selection errors original/competing 142/226 at 0, 141/227 at -0.15 and 141/226 at -0.30. Locked -0.30. Reproduced unmodified enc50 IDs across 1260 cases. Versus avg, pooled noise delta -0.313 pp [-0.747,0.102], competing -1.383 [-2.202,-0.513], original +0.146, natural fast +0.380. Reject for general deployment. Scripts e02_calibrate.py and e02_scores.py.

## 2026-12-23
- E03 score probes. Frozen V5 on E01 panel. Model preference is a major bottleneck. See reports/E03/DECISION.md. Duplicate exact trained labels are not evidence of semantic correctness.
- E03-C matched enc50 at step 48 plus 0.3 CTC KL toward clean V5. WER 31.16 original, 40.40 noise, 48.27 fast cafe, 49.66 MUCS. Reject. reports/E03/anchor_48.pt is a partial state dict.
- E04 fresh 768 original clips, 751 groups, 25% noisy, decoder and joiner only. Standard vs additional 0.3 pairwise softplus loss. Both selected 16/64. WER original 31.05 vs 31.12, noise 40.50 vs 40.52, cross 44.01 vs 43.88. Reject both. See reports/E04/scores.csv.
- E03 beam4. V5 unchanged. WER 29.96 original, 38.96 noise, 52.49 competing, 41.36 separate sources. Streaming matched 39/39. Adopt experimental baseline only. scripts/e03_beam_scores.py.
- E05. Test breadth at matched exposures across 3072 slots, 384 repeated vs 3072 unique recordings. Manifests built and audio verified. Preflight only, isolated steps 1 and 33 per arm. No E05 trained weights or reserved recognition scores. Matched update 256 and validation-selected comparisons are prespecified. See reports/E05/PLAN.md.

## E05 execution · 23 December 2026
Training completed without changing the locked settings. Same original supplied transcripts, 4.09 hours per arm, 256 updates, 64-update validation cadence. All eight partial weight checkpoints saved. Selection locked repeat_192 and diverse_256. V5 beam compared with both and repeat_256. Parallel CPU replay isolated each stream and checked PCM identity. Original scripts/e05_reserved.py aggregated the results. scripts/e05_paired.py independently checked rates and added paired CER estimates. Scripts e05_environment and e05_report provide the four-environment sensitivity check and report. No deployment. Results in reports/E05/RESULTS.md. Do not rerun the locked training scripts against existing files.

## E06 frozen V5 diagnostics · supersedes planned clean continuation
See reports/E06/README.md, summary.txt and context.txt. No training or deployment. Convolution chunk handling alone cost 2.30 greedy WER points on 174 VAANI test clips at fixed attention. Experimental full-context endpoint lowered beam WER 25.29 to 23.72 and E05 original 40.58 to 39.09, but fast results disagree and CPU finalization is slow. Keep V5. No single explanation for residual substitutions.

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
