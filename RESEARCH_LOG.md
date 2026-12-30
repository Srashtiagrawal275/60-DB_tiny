# Research log

## 2026-12-23

The VAANI panel contains 4392 reference words across 251 groups. With identical references, adding cafeteria audio at 10 dB caused 478 extra word errors compared with 130 from ffmpeg atempo 1.25. Of the cafeteria increase, 326 came from substitutions, 157 from deletions and -5 from insertions. Prioritize competing speech. DEMAND is evaluation-only.

Natural fastest vs slowest 25 clips per language by reference words per total second showed deletion rates of 7.31 vs 4.26 percent English, 5.26 vs 3.89 Hindi, 5.12 vs 1.68 mixed. Silence and speaker differences confound those rates. Artificial speed-up also raises deletion rate. Neither proves a temporal resolution bottleneck. Blank bias B01 traded deletions for other errors.

[PCEN](https://arxiv.org/abs/1607.05666) motivates channel-wise gain adaptation. F01 tested a cheaper running log-energy adjustment with no new weights or future frames. This differs from learned PCEN. Its regression argues against this fixed correction. [Icefall streaming export](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/export-onnx-streaming.py) provides a deployment reference. Keep existing geometry during isolated training tests. A new Conformer or subword vocabulary would require substantial retraining and confound these tests.

[CoSHE-500](https://huggingface.co/datasets/Trelis/CoSHE-500) is an evaluation subset under CC BY-NC 4.0 with upstream overlap by construction. No permission assumption, download or integration. Usable hours, speaker split, audio and text quality remain unverified. No additional dataset has passed admission.

The separate pilot generator matched raw_text, text, sample count and offset against pre-existing pack indices. It sampled 768 unique groups in the 2 to 8 second bin and checked PCM level, rails and duplicates. No exact PCM overlap with the 1732 cached dev clips. This establishes provenance, not semantic correctness. scripts/v5_rate_rank.py ranked 181520 pinned records using original word rates and existing signal measurements, rotating groups within language and length bins and prioritizing the 90th percentile. No recognition scores were used. Only 114 mixed clips were shorter than 2 seconds. Counts depend on segmentation. The ranking flags 23 signal checks without discarding them.

## E01 evidence
At matched update 32 competing speech loss for clean, 25% and 50% was 0.56988, 0.55417 and 0.54356 respectively. Original loss was 0.28583, 0.28274 and 0.28129. Selected durations differ, so the final WER comparison is of training strategies. On the same 24 unaugmented seen examples, clean training cut RNN-T loss from 0.26765 to 0.15126, but clean selection loss moved only from 0.28665 to 0.28569. Evidence of much stronger training fit than transfer. Global five-epoch convergence remains unknown. The 25% minimum occurred at the data cap.

On pooled noise the 50% arm reduced substitutions from 31.30 to 29.62 and insertions from 3.74 to 2.67 percent but increased deletions from 5.55 to 8.19. This measured change warrants a new model-specific calibration check despite B01 failing on unchanged V5. No evidence that an architecture change is needed yet.

DEMAND doi 10.5281/zenodo.1227121. Authors specify CC BY-SA 3.0 in record description despite CC BY 4.0 metadata. Apply ShareAlike conservatively and retain attribution. Six new archives verified against publisher checksums. All eight recordings were mono 16 kHz channel extracts around 300 s with no observed full-scale samples. Environment transfer and unseen noise generalization remain limited by one recording per test environment.
E02 | In V5 original alignments 674/850 errors were substitutions. Adding one competing voice changed 509 previously correct reference positions into substitutions and 58 into deletions. Of 928 new incorrect words absent from clean hypotheses and references, 69 appeared in the background clip transcripts vs 55.86 mean over 5000 target-language-stratified shuffles. Exploratory, includes partial background clips with full text. Direct word copying alone explains little. Acoustic vs predictor vs annotation contributions unresolved. See scripts/e02_interference.py.

## E03 scoring and transfer
RNN-T alignment sums on the 180-clip E01 original panel favor the incorrect substitution under both supplied and decoded surrounding words in 456/674 cases. Even among 193 equal-token-length pairs with supplied context, 161 favor the alternative. Cross-script choice and word frequency matter but cannot account for the whole error set. Adding a competing voice reverses reference preference for 279/509 newly substituted positions. The shared encoder and predictor contributions are not uniquely identifiable from these scores. Do not assume a single cause such as model size, reference quality or undertraining. scripts/e03_summary.py and scripts/e03_compare.py summarize saved data. Context checks rejected an immediate chunk or history change.

Prior panel beam results were replicated to check a new stateful implementation, then extended to five noise settings, accelerated cafe, 180 NISP/Lahaja/MUCS clips and 39 packet checks. See reports/E03/beam_scores.csv. Beam helps across more settings than the tested weight changes. Partial results can revise. No production or mobile qualification.

Data discovery checked official Common Voice 28 English terms, AI4Bharat IndicVoices Hindi, Svarah, CoSHE-500, NaraDatum and eQOURSE. See reports/E05/PLAN.md for links, access, commercial constraints, duplication and coverage. HEAD checks only, no new speech imported. E05 preflight found different first-step gradients despite equal losses. Reset model and seed both arms and disabled stochastic gradient modifiers equally in experimental copies. Matched first-step loss and gradient norm now agree. This is not proof that the modifiers explain prior WER.

## E05 decision
The exposure-controlled arm B beat A at update 256 by 0.320 WER points for the five-noise pool (95% CI 0.051 to 0.593 improvement). Of 57 net word errors saved, 55 came from the competing-speech condition. Excluding competing speech, the difference was only -0.014 pp [-0.310, +0.271]. B improved competing speech versus V5 by 2.80 pp but increased original English WER by 2.10 pp. The result supports diversity specifically for competing speech. Both arms used the same added noise schedule and E05 does not isolate augmentation as the cause of the regression.

The 3.5 words/s threshold captured only 2 English, 3 Hindi and 14 mixed test clips. The locked highest-quartile comparison includes slower clips as required. Additional fast conversational evaluation coverage is valuable. No basis for bulk training data acquisition from this run.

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
