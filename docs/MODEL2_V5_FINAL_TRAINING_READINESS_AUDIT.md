# Model 2 V5 final training readiness audit

**B. READY AFTER SPECIFIC FIXES** · 20 December 2026

Keep the six-stack architecture and eight-token predictor unchanged. Do not launch the full run yet. The model passes numerical checks. The available V5 artifact is a weights-only initialization, the data path does not select the intended normalized targets, and stream finalization remains unresolved.

## Decision gates

|Check|Status|Evidence and action|
|---|---|---|
|Runnable continuation|FAIL|No V5 run YAML found. The V4 full recipe uses v4_full_w4, starts from u4000 and stops at 36,200. Select the filtered manifest, an isolated output directory, context_size 8, explicit continuation policy, LR schedule and a later stop before launch. Do not reuse a stale last.ckpt.|
|State continuity|FAIL|No V5 optimizer, scaler or scheduler payload. Require a verified state migration for exact continuity, or separately approve a fresh optimizer and scaler with an explicit schedule. Neither was applied to a saved model.|
|Target and scoring consistency|FAIL|Resolve the text field and evaluation policy together. Verify the effective row list including CTC exceptions before training.|
|Stream completion|FAIL|The model API accepts full windows only. Require a tested end-of-stream wrapper with valid lengths and final emission masking before deployment.|
|Architecture redesign|PASS|No evidence justifies changing the network. Preserve tensor names and shapes, including legacy unused parameters, for compatibility.|

## Implementation and specification

Compared configs/model_zipformer2.yaml, configs/v4_full.yaml, docs/ACCURACY_IMPROVEMENT_PLAN_SIMPLE.md step 3 and docs/MODEL2_PROGRESS_REPORT.md with src/audio/features.py, src/data/packed.py, src/models/zipformer2, src/training/train_arch.py and the actual checkpoint preset. No separate signed V5 recipe was located.

|Check|Status|Observation|
|---|---|---|
|Audio and features|PASS|Mono by channel averaging, resample to 16 kHz. Packed signed little-endian int16 divided by 32768. Uncentered 400-sample Hann, 160-sample hop, 512-point FFT, 80 HTK mel bands, log(power + 1e-6), stored CMVN. Raw PCM has no independent rate header.|
|Subsampling|PASS|For F valid feature frames, Conv2dSubsampling yields floor((F−7)/2) × 192 at nominal 50 Hz. Final downsampling rounds half that length up to 25 Hz × 224.|
|Zipformer2|PASS|Checkpoint equals zf2_c17 plus context override. Six stacks with two layers each. Rates divided by 1/2/4/8/4/2 respectively, widths 192/224/224/224/224/192, heads 4/4/4/8/4/4, convolution kernels 31/31/15/15/15/31.|
|Heads|PASS|101 × 256 embedding, grouped predictor convolution [256,4,8], 256 output. Joiner projects 224 and 256 to 256, adds, tanh, projects to 101. Auxiliary dropout 0.1 and 224→101 CTC.|
|Counts|PASS|Front end 611,953 + encoder 15,438,594 + predictor 34,048 + joiner 149,349 + CTC 22,725 = **16,256,669**. Phone without CTC **16,233,944**. Original total 16,250,525. YAML comment claiming 16.02M for 101 tokens is stale.|
|Phone export|NOT TESTED|Logical count excludes only CTC. No new ONNX, quantization, device size or latency benchmark.|
|Default preset|WARNING|Base YAML remains context 2. build_model applies model_overrides. The widened checkpoint requires 8. No automatic inference from checkpoint by trainer.|

## Checkpoints and progress

- **PASS** Source C:/STT-60db-data-c/checkpoints/v4_full_run1/final_u036200.ckpt SHA-256 5c1d8891b078051c5846a227260419831729efb50cb81c63487736b0f4907c5e matches conversion provenance. V5 experiments/v5/init/u036200_ctx8.ckpt SHA-256 6cc41297297801ce9b9dd7b70caddfd75a38ce2c6414a12e48784a8cdef56614. Strict loads for both, no ignored keys. All other state tensors bit-identical, including CMVN.
- **PASS** scripts/v5_widen_predictor.py places the old kernel in indices 6–7. All 6,144 older coefficients were exactly zero. Maximum projected predictor error 3.815e−6 over 2,000 seeded histories including start padding, below 1e−4. Old and new eval-mode greedy sequences agreed on four real validation examples. Equality is an initialization property, not a guarantee of improved accuracy.
- **PASS** Original ScaledAdam restored 83 grouped state entries, Eden batch 36,199 and epoch 5.8656810295, AMP scale 65,536. Saved LR **0.014509018743790165**. Completed update **36,200**, hours_seen **2721.675997708346**. Next successful update would be **36,201**. Scheduler uses the pre-increment counter.
- **FAIL** Exact V5 starting LR is undefined. The saved LR belongs to V4. Original second moment [1,256,4,2] cannot directly serve the widened kernel. V5 contains model, meta, state and tokenizer only. last.ckpt requires all training states. init_from without init_weights_only expects missing opt/scaler. The weights-only branch preserves update and hours but restarts data order, optimizer and scaler, then advances Eden to 36,200. A 500-batch warmup is already exhausted there. The widening script’s warmup expectation is therefore unsafe without a deliberate schedule.
- **WARNING** train_arch increments progress after scaler.step even if overflow skips the actual update. No overflow was observed in smoke steps. Confirm successful-step accounting before relying on counters.
- **NOT TESTED** Exact widened-state resume, interrupted-run replay, full-batch memory, multi-GPU synchronization and long-run stability.

## Streaming

|Check|Status|Finding|
|---|---|---|
|Window and context|PASS|45 feature frames per call, advance 32 (320 ms), 13 additional frames (130 ms), 16 internal frames per chunk and 128 cached left frames (2.56 s). First full window requires 465 ms of raw samples including the 25 ms analysis window.|
|Causality|PASS|Chunk attention allows within-chunk context. Chunk-aware convolutions and cached history constrain completed chunks. Perturbing features from index 109 onward changed none of the first 24 encoder outputs, later max change 0.2021. This is chunk causality, not per-frame causality.|
|Cache and continuity|PASS|Fresh encoder, front-end and processed-count states per utterance, masked initial history, carried across 10–12 complete windows. Counter advanced by 16 per call. Eight outputs per step. Compared 17- and 53-frame incoming packets buffered into the same required windows. Max difference zero. Complete-prefix agreement with offline below 5.1e−7 supports no skips or repeats.|
|Arbitrary model chunks|NOT TESTED|The deployed geometry is fixed. Transport packet boundaries changed, the 320 ms attention grid did not. Moving that grid changes permissible within-chunk context and can change predictions.|
|Partial tail|FAIL|forward_chunk asserts 45 frames. stream_rnnt decodes all eight outputs and accepts no valid-tail length. The audit harness padded log silence and trimmed to offline length. This is an audit workaround only. Invalid extra frames could emit tokens.|
|Greedy stability|PASS|Trimmed streaming encoder sequences decoded identically to offline in all four examples. Extra padded outputs did not add words on these examples. Final encoder vectors differed because padded context differs from offline termination.|

|Validation example, zero-based index|Features|Valid / padded outputs|Max full-prefix error|Max error including tail|
|---|---:|---:|---:|---:|
|IndicVoices Hindi 826|369|91 / 96|4.29e−7|0.2163|
|MUCS Hinglish 1405|353|87 / 88|5.07e−7|0.4833|
|People’s Speech English 5|352|86 / 88|4.96e−7|0.2603|
|Common Voice India English 2|416|102 / 104|4.62e−7|0.2437|

## Losses and controlled smoke tests

- **PASS** cp_test4_v1 ordered token hash matched checkpoint. Blank 0, unknown 1, space an ordinary code point. No unknowns in either training target field. Predictor starts with seven masked −1 slots and blank. Greedy RNN-T retains repeats, advances on blank and caps emissions at five per frame. CTC collapses adjacent repeats then removes blank. Synthetic [2,2,0,2] decoded to [2,2].
- **PASS** collate concatenates targets and preserves per-row lengths. CTC uses float log-softmax, time-major logits and true encoder lengths. RNN-T splits the same targets, pads to U with zero, prepends blank for U+1 predictor steps and passes int32 true lengths and labels to torchaudio. Both use summed loss divided by total target tokens. Verified total = RNN-T + 0.3 × CTC under current defaults. V5 run weights are unconfigured.
- **PASS** Five existing tests directly invoked after pytest failed internally on NodeId._str_cache. Padding invariance, predictor start, brute-force tiny RNN-T likelihood, future masking and shapes passed. These generic tests supplement real V5 runs. No full-suite pass claimed.
- **PASS** Two two-clip batches of filtered training audio per device in independent in-memory copies. CPU FP32 and CUDA autocast with temporary GradScaler 128, fresh ScaledAdam LR 0.001 for diagnostics only. No checkpoint saves. Encoder lengths [93,76] / [94,67], target lengths [41,31] / [41,41]. No nonfinite losses, populated gradients or post-step weights, shape errors or smoke OOM. CUDA validation also completed.
- **PASS** All model parameters require gradients and were registered in optimizer. New-tap gradients nonzero. 6,024 and 6,072 of 6,144 coefficients changed on successive steps. This establishes working fresh optimizer state only.
- **WARNING** Twelve layer-level bypass_scale tensors got no gradient on both steps. zipformer.py line 658 declares a legacy unused parameter per layer, separate from active bypass modules. No requires_grad freeze. Preserve for strict loading.

|Device / step|CTC|RNN-T|Combined|
|---|---:|---:|---:|
|CPU 1|0.37897|0.13170|0.24539|
|CPU 2|0.91724|0.30886|0.58403|
|CUDA AMP 1|0.27081|0.08931|0.17055|
|CUDA AMP 2|0.79595|0.29978|0.53856|

## Training manifest and evaluation policy

- **PASS** data/manifests/model2_v5_train_manual_filtered.jsonl compared byte for byte in order to the original after skipping only the five unique IDs in model2_v5_manual_exclusions.csv. Original 181,525 clips / 314.840443 h. Removed 33.23 s. Remaining **181,520 / 314.831212 h**, no duplicate IDs. No clips over 20 s.
- **PASS** Zero matching IDs, groups, original text or project-normalized text against the 13 EVAL_SETS in scripts/m2_cleanup_proposal.py plus v5_dev_vaani. Only metadata used for test split checks. **WARNING** Course/shard proxies and different identifiers cannot exclude all shared speakers or re-encoded audio. **NOT TESTED** Acoustic near-duplicate search across splits.
- **WARNING** 72,898 hi, 36,689 hi-en and 71,933 en. Labels retained byte for byte. Spoken language and transcript accuracy remain unverified across the corpus. Five deliberately high-risk failures do not estimate population prevalence.
- **PASS** text_orig and text_norm remain separate. Zero differences against the project normalizer applied to text_orig.
- **FAIL** 7,504 rows have text different from text_norm. Both collate and trainer eligibility read text. src/evaluation/evaluate.py scores stored text and decoded hypotheses without applying the proposed normalization to both. Select one versioned target policy explicitly and keep historical scoring separately.
- **FAIL** Current text drops 104 rows under 0 < U ≤ T, leaving 181,416. Another 31 require more frames due to adjacent repeats. Using text_norm would drop 105 and miss another 30. CTC requires T ≥ U + adjacent equal pairs. zero_infinity silently zeros impossible CTC contributions while RNN-T can still train. Decide how to handle these rows explicitly without silently changing the approved manifest.

## Validation before full training

**PASS** Fresh greedy RNN-T evaluation of the unmodified widened checkpoint on the configured fixed v1_val before any smoke update. Common Voice India dev was evaluated separately in a fresh process from the unchanged file. No test scores used for decisions. Corpus edit counts divided by total reference units, Unicode code points including internal spaces for CER, whitespace words for WER. Last two columns are a diagnostic re-score applying the existing proposal to both sides.

|Split / source|Clips|CER|WER|Normalized CER|Normalized WER|
|---|---:|---:|---:|---:|---:|
|v1_val Hindi · IndicVoices|584|26.38%|50.34%|26.39%|50.34%|
|v1_val Hinglish · MUCS|540|26.82%|35.71%|26.81%|35.65%|
|v1_val English · People’s Speech|800|67.30%|91.39%|67.30%|91.38%|
|**v1_val pooled**|**1,924**|**46.07%**|**65.54%**|46.07%|65.52%|
|v1_cv27_india_dev · Indian English|400|25.40%|54.04%|25.40%|54.04%|
|Diagnostic pool of Hindi, Hinglish and CV India|1,524|26.37%|46.01%|26.37%|45.99%|

**WARNING** The last pool is a derived comparison, not the official fixed split. People’s Speech is non-Indian English. The separate V5 Vaani dev index lacks packed offsets and was not scored. Historical “about 70%” in docs/V4_FULL_RUN_PROGRESS_2026-12-17.md is Vaani v3_eval_vaani word accuracy at 36,200, reported as 71% Hindi, 69% Hinglish and 69% English. Formula 100 × (1 − WER), including insertion penalties. It is neither character accuracy nor pooled fixed-validation accuracy. Historical test results were not rerun.

Evidence in reports/v5_readiness_* includes validation hypotheses, source state restoration, streaming comparisons, data counters and CPU/GPU logs. No full run, dataset edits, checkpoint writes, configuration or architecture changes.

**B. READY AFTER SPECIFIC FIXES**
