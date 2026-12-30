# Model 2 V5 blocker resolution · revision 1

**B. READY AFTER USER APPROVAL OF SPECIFIC DATA OR TRAINING CHANGES**

The versioned path passed local qualification. Keep the architecture unchanged. Approval is requested for the optimizer migration and schedule, normalized references, and the RNN-T-only treatment of 135 records. No records need exclusion. The old trainer still implements the old behavior. Do not launch V4 or treat this bounded qualification configuration as a full-run recipe.

|Area|Status|Result|
|---|---|---|
|P0 continuation|NEEDS APPROVAL|Targeted migration and continuing Eden passed GPU and replay checks. The prior for new moment entries is a policy choice.|
|P0 normalization|NEEDS APPROVAL|All 181,520 training targets round-trip. Approve the existing tn-v2-proposal for references. Validation has 14 unrepresentable references, disclosed below.|
|P0 CTC|NEEDS APPROVAL|Keep full RNN-T on every record and compute auxiliary CTC on feasible rows only.|
|P1 final chunk|PASS|New PCM adapter passed all 25 cases. No encoder changes.|
|Local single-GPU execution and checkpoint replay|PASS|Temporary states only. One historical-size accumulated update also passed.|
|Kaggle dual GPU|NEEDS APPROVAL|Unverified. The remote listing showed V5 preparation and old runs, no staged V5 r1 training bundle or attached two-GPU session. No code, data or credentials uploaded and no job submitted. Stage and qualify the actual distributed entry point before a distributed run.|

## 1. Optimizer and scheduler

**Problem and cause.** The V5 initializer contains weights and progress only. scripts/v5_widen_predictor.py expanded the predictor kernel. src/models/zipformer2/optim.py stacks parameters by dtype and shape, storing the state on the first member. Blindly restoring the old moments gives a shape error. The weights-only branch in src/training/train_arch.py would discard history and move a nominal 500-step warmup straight to batch 36,200.

**Implemented in** [src/training/v5_r1.py](../src/training/v5_r1.py). The new path checks both hashes, strict model loads, tokenizer mapping, parameter order, bucket membership and state shapes. All unchanged weights including CMVN are bit-identical. V5 has the two trained taps at positions 6–7 and six zero taps at positions 0–5. The new coefficients share an existing parameter tensor.

- Restore all 83 ScaledAdam state groups from final_u036200.ckpt. Only decoder.conv.weight changes shape and it is a singleton bucket in both models. Preserve the original two entries of delta and exp_avg_sq exactly in [1,256,4,8] instead of [1,256,4,2]. New momentum starts at zero. Seed each new second moment with the mean of its two trained neighbors for that output/input pair. The shared step is already mature, so zero variance would give an unusually large first normalized gradient. The mean is a prior, not observed history. Recompute parameter RMS from the wider weights and retain scalar scale history. No fresh optimizer required for this verified pair.
- Preserve optimizer step **36,186**, global update **36,200**, **2,721.675997708346** audio hours and AMP scale **65,536**. The source counters differ by 14. The old loop increments even when AMP skips. The cause of each historical difference is unknown. Do not rewrite either counter. On overflow the new commit returns false and requires replay without advancing update, hours or cursor.
- Continue Eden with base 0.045, batch scale 7,500, epoch scale 3.5, 464 hours per schedule epoch and completed warmup. At completed update u and hours h, LR = 0.045 × (1 + (u/7500)²)^(−1/4) × (1 + (h/1624)²)^(−1/4). This retains the original audio-time scale despite a changed dataset size. Use completed hours before the next step so batch length cannot change its starting LR. V4 counted the incoming audio before scheduling. No new warmup or reset.
- Saved batch 36,199, Eden epoch 5.8656810295, LR 0.014509018743790165. **First V5 update 36,201 uses 0.014508826589878907**. The isolated five-step run ended at 0.014508021394338226. Each LR matched the formula within 1e−12. A continuation of the decay curve avoids a restart spike. These short tests do not determine optimal long-run LR.

**Verification.** [GPU smoke log](../reports/v5_r1_smoke.log) and [accumulation log](../reports/v5_r1_accum.log). On an RTX 3050 Laptop GPU, five distinct successful AMP updates plus one replay. All 625 gradient-bearing tensors changed, including all 6,144 new coefficients. All 637 registered tensors were included. The 12 legacy layer-level bypass_scale parameters identified in the audit remain unused with no gradients. No architecture changes. ScaledAdam clipping activated on small batches. No nonfinite losses, gradients, weights or AMP skips observed. Restoring a temporary checkpoint after 36,202 reproduced update 36,203 with identical LR, loss 0.7677816153 and maximum parameter difference 0.0. Temporary files were removed. The r1 format stores model, optimizer, Eden, scaler, progress and Python/Torch CPU/CUDA RNG. The replay used the same supplied batch, not a full epoch sampler or multi-rank restart.

## 2. Reference policy and evaluation

**Problem and cause.** The old collator reads text. It ignores text_norm even where the cleanup manifest supplies a different target. The evaluation harness scores the prior stored text without the proposed policy.

**Fix.** [scripts/v5_r1_data.py](../scripts/v5_r1_data.py) reuses text_norm from scripts/m2_cleanup_proposal.py without adding rules. The r1 collator validates text_orig against text and checks the stored text_norm against that function before presenting the normalized target through a temporary view. No manifest writes. All 7,504 differences are accounted for, comprising 3,872 Hindi, 2,737 Hinglish and 895 English. Existing whole-word English and Hindi maps, NFC, nukta and nasal-sign handling are unchanged. Strict scoring compares stored evaluation text with literal decoded output. Reference-normalized scoring applies the same policy to the reference alone. Predictions are never rewritten. A spelling difference can still count as an error. This differs intentionally from the earlier two-sided diagnostic.

**Tests.** Re-scored saved pre-training greedy hypotheses from the readiness audit. Corpus edit-distance percentages below are CER / WER. No new test-set evaluation. [Machine-readable scores and counts](../reports/v5_r1_data.json).

|Validation source|Clips|Strict CER / WER|Reference-normalized CER / WER|
|---|---:|---:|---:|
|Hindi · IndicVoices|584|26.38 / 50.34|26.38 / 50.34|
|Hinglish · MUCS|540|26.82 / 35.71|26.81 / 35.65|
|English · People’s Speech|800|67.30 / 91.39|67.30 / 91.38|
|v1_val pooled|1,924|46.07 / 65.54|46.07 / 65.52|
|Indian English · Common Voice dev|400|25.40 / 54.04|25.41 / 54.07|

**Vocabulary. PASS for training.** All selected training targets encoded and decoded exactly using 101 tokens, with no blank or unknown in the targets. **FAIL for complete validation character coverage.** Fourteen MUCS references contain ऱ (U+0931), absent from the vocabulary. [Affected IDs](../reports/v5_r1_validation_oov.csv). They remain scored as Unicode text in both metrics. No substitution, exclusion or tokenizer edit. This limits achievable exact-match accuracy. Neither automated normalization nor the audit establishes semantic correctness of every spelling.

## 3. Exact CTC accounting

**Problem and cause.** The former 0 < U ≤ T filter discarded valid RNN-T examples and missed repeated labels. With zero_infinity enabled, impossible CTC alignments could silently contribute zero. The new scan uses feature_lengths and the actual model output_lengths on each packed sample count. F = max(0, floor((samples − 400)/160) + 1), T = max(0, ceil(floor((F − 7)/2)/2)). Runtime masking uses the encoder-returned lengths. For U target tokens and R adjacent equal pairs, minimum CTC frames = U + R. A run of three identical tokens needs two intervening blanks.

|Target|Feasible|U > T, old filter rejects|U ≤ T < U + R, old filter misses|Total infeasible|
|---|---:|---:|---:|---:|
|Original|181,385|104|31|135|
|Normalized|181,385|105|30|135|

No empty targets. The same 135 IDs are affected. One Vaani Hinglish row moves from repeat gap to length excess. [Per-clip ledger with exact lengths and reasons](../reports/v5_r1_ctc.csv).

|Normalized source|Language|U > T|Repeat gap|Affected|
|---|---|---:|---:|---:|
|NPTEL|English|93|25|118|
|Vaani English|English|0|4|4|
|Vaani Hinglish|Hinglish|5|1|6|
|Shrutilipi|Hindi|4|0|4|
|Vaani Hindi|Hindi|3|0|3|
|Other sources|All|0|0|0|

English 122, Hindi 7, Hinglish 6. Feasible counts are 71,811 English, 72,891 Hindi and 36,683 Hinglish.

**Fix and tests.** r1 losses compute full RNN-T for all targets and run CTC only on feasible rows, using their own token denominator, zero_infinity disabled. Total = RNN-T + 0.3 × CTC. No target truncation or new exclusion file. The mixed batch returned [false, false, true] for CTC eligibility with finite RNN-T 0.601584 and CTC 0.666254. The two-infeasible batch produced RNN-T 0.510477 and CTC 0. The unchanged legacy trainer does not implement this policy. Use the versioned path only.

**Integrity. PASS.** SHA-256 0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520 matches the approved five-exclusion manifest. 181,520 unique rows, 314.831212 h. Zero matching IDs, speaker/group keys, original references or normalized references against the 13 cleanup evaluation indexes plus V5 Vaani dev. This metadata check cannot rule out re-encoded duplicates or speakers hidden behind different group IDs.

## 4. Stream finalization

**Problem and cause.** The original stream_rnnt calls require 45 feature frames and always decode eight outputs. Naive padding can create extra emissions and dropping the remainder loses speech.

**Fix.** [src/streaming/v5_r1.py](../src/streaming/v5_r1.py) provides V5Stream(model.eval()). Supply mono float 16 kHz PCM to push and set final=True exactly once. Each call returns only newly emitted IDs. Normal windows use 7,440 samples and advance 5,120, retaining the 320 ms step, 130 ms feature context and original left cache. At EOS, preserve the residual samples, complete only the partial analysis window with zeros for context, count only real complete windows for output length, and supply missing ConvNeXt right context at the convolution boundary. The cached encoder sees only valid subsampled frames in blocks of at most 16. Decode only the returned valid length. Fewer than 1,680 samples produce no valid encoder frame, matching offline geometry. A second flush is rejected.

**Tests. PASS.** [25-case log](../reports/v5_r1_stream.log) records name, samples, valid outputs, streamed and offline token counts, equality. All 17 synthetic boundary cases and eight real cases matched offline greedy IDs, including four speech clips cut 137 samples early. Tested empty, sub-window, first valid frame, 7,440 and 12,560 sample boundaries ±1, and arbitrary lengths. One-shot and 317-sample packets matched. Frame totals equaled offline lengths. Tested Hindi, Hinglish, Indian English and People’s Speech. For example, 7,439 samples produce nine valid outputs, 7,440 produce ten. Residual context and floating-point ordering may change near-tied logits on other audio. This verifies the PyTorch adapter, not the phone export. Callers must select the new adapter.

## 5. Scope and reproduction

Use the project GPU environment from the repository root. New files only. The original scripts, model, configs, checkpoints and datasets remain intact. Both source checkpoint hashes were rechecked after execution.

|Module run with python -m|Purpose|
|---|---|
|scripts.v5_r1_data|Validate the manifest and regenerate the ledger and paired metrics using the existing validation hypotheses|
|scripts.v5_r1_stream_check|Run finalization regressions|
|scripts.v5_r1_smoke|Isolated migration, mask checks, gradient coverage and checkpoint replay|
|scripts.v5_r1_accum|One isolated accumulated update using [qualification config](../configs/v5_r1_qualification.yaml)|

The single-GPU accumulation test used four microbatches of 24, 18, 12 and 9 clips at the 72-second padded limit. Total real duration 281.4 seconds. Losses 0.79794, 0.77216, 0.59292 and 0.87973. Peak CUDA allocated 1,535.46 MiB, reserved 3,682 MiB. AMP scale stayed 65,536. A separate mixed-language 69.887-second batch peaked at 1,348.58 MiB allocated. These are allocator measurements for selected batches, not worst-case capacity guarantees. Distributed gradient equivalence, long sequences, full sampler recovery, long-run convergence and Kaggle memory remain unverified. No full-run launcher was enabled.

**B. READY AFTER USER APPROVAL OF SPECIFIC DATA OR TRAINING CHANGES**
