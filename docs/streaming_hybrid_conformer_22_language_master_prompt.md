# MASTER ENGINEERING INSTRUCTIONS

## Debug, Train, and Expand My Streaming Hybrid Conformer ASR Model to 22 Indian Languages

> **Execution rule:** Audit and diagnose the current training collapse
> before starting another full training run. Build the codebase to
> support future multilingual expansion, but do not compromise the
> current three-language debugging work.

------------------------------------------------------------------------

# PART A --- ROLE, OBJECTIVE, AND CURRENT PROJECT

## 1. Your role

Act as a senior Automatic Speech Recognition (ASR) researcher, speech ML
engineer, and PyTorch debugging specialist.

Your responsibility is to investigate, debug, train, and improve my
existing multilingual streaming Speech-to-Text model.

This is a real project. Do not simply rewrite the model, change random
hyperparameters, or launch another long training run without identifying
why previous runs failed.

**Primary objective:** Achieve reliable and high transcription accuracy
for Hindi, Indian English, and Hinglish while preserving streaming
capability and preparing the codebase for future support of 22 Indian
languages.

Accuracy is the priority. Model size and latency should be optimized
without unnecessarily sacrificing accuracy.

## 2. Current and long-term language requirements

### Current training languages

1.  Hindi --- Devanagari script.
2.  Indian English --- Latin script.
3.  Hinglish --- natural Hindi-English code-switching, supporting both
    Devanagari and Latin text.

### Long-term target

The project is intended to support 22 Indian languages. Build reusable,
language-independent data, tokenizer, training, and evaluation
infrastructure now, but initially train and validate only the three
languages listed above.

Do not claim support for a language merely because its script can be
tokenized. A language is supported only after representative training
and independent evaluation.

## 3. Dataset and training requirements

-   Current dataset: approximately 497 hours. Verify this from actual
    manifests and audio durations.
-   Use the existing project dataset and verified metadata.
-   Do not assume every audio file or transcript is correct.
-   Check actual language distribution, speaker distribution, transcript
    quality, audio duration, sample-rate consistency, and dataset
    splits.
-   Avoid speaker leakage between training and validation/test sets.
-   Train the acoustic student model from scratch, with random
    initialization and no pretrained ASR weights.
-   Use 60db.ai data where access and licensing permit.
-   Use 60db.ai models as external teachers/evaluators where their
    interfaces and usage permissions allow.
-   Do not silently substitute a pretrained teacher for the
    scratch-trained student.
-   Clearly distinguish student training, teacher evaluation, and
    pseudo-label generation.

------------------------------------------------------------------------

# PART B --- EXACT EXISTING MODEL ARCHITECTURE

## 4. Existing architecture --- do not replace without evidence

The project uses a streaming Conformer encoder with a hybrid RNN-T + CTC
output.

**Implementation:** `src/models/hybrid_rnnt_ctc.py`\
**Preset:** `h_v1_4x`

The architecture follows the design principles of NVIDIA Hybrid
FastConformer, but my model is implemented and trained from scratch
without pretrained weights.

### Audio pipeline

``` text
Input audio: 16 kHz mono
        |
        v
80-bin log-Mel features
10 ms feature frame interval
        |
        v
CMVN normalization
        |
        v
2 causal convolution layers
Stride 2 in each layer
        |
        v
4x temporal subsampling
One output frame every 40 ms
        |
        v
12 streaming Conformer blocks
        |
        +-----------------------+
        |                       |
        v                       v
     CTC head               RNN-T head
   Stage 1: NOW           Stage 2: LATER
```

### Encoder configuration

  Parameter                     Existing setting
  ------------------------ ---------------------
  Architecture               Streaming Conformer
  Preset                                 h_v1_4x
  Conformer layers                            12
  Model dimension                            256
  Attention heads                              4
  Feed-forward dimension                    1024
  Convolution kernel                           9
  Dropout                                    0.1
  Subsampling                                 4x
  Input features                  80-bin log-Mel
  Audio sample rate                       16 kHz

### Parameter count

  Component                                    Parameters
  ----------------------------------- -------------------
  Encoder                                           18.5M
  CTC head                                          0.13M
  RNN-T predictor and joint network                 1.33M
  Total                                 Approximately 20M

The RNN-T predictor uses an LSTM with hidden dimension 320, and the
joint network dimension is 320.

### Streaming configuration

The model is designed to operate in real time:

-   Current attention context: approximately 320 ms.
-   Past audio context: approximately 2.5 seconds.
-   No future audio access.
-   Streaming inference should maintain the intended low-latency
    behavior.

Verify that actual attention masks, convolution caches, chunk
boundaries, and state management implement these requirements. Do not
assume the implementation is correct merely because the configuration
claims it is streaming.

------------------------------------------------------------------------

# PART C --- PREVIOUS TRAINING FAILURES

## 5. Critical failure history

Two training runs have collapsed to exactly the same output.

### Observed failure

Every one of the 300 validation transcripts is the same word:

`so`

This happens regardless of the input audio or language.

Examples:

  Language   Reference                  Model output
  ---------- -------------------------- --------------
  Hindi      हाँ                         so
  English    correct                    so
  Hindi      सर बल्ब का दाम उतना ही      so
  Hindi      जी क्या क्या लगेगा आप बताइए   so

### Update-3,000 evaluation

  Language       CER
  ---------- -------
  English      0.980
  Hindi        1.000
  Hinglish     0.980
  Macro        0.987

The old run had the same evaluation result at update 6,000.

### Training loss

-   Loss decreases initially.
-   It becomes nearly flat around update 1,000.
-   It remains approximately between 5.3 and 5.7.
-   The model does not learn useful transcription behavior.

### Previous experiments

The following changes did not solve the issue:

1.  Tokenizer changed from 2,048 pieces to 512 pieces.
2.  Warmup changed from 3,000 to 1,500 updates.
3.  The model continued producing the same word.

By update 3,000, the model had seen approximately 172,000 clips,
averaging around 12 words each, across all three languages.

Therefore, do not assume the failure is caused by insufficient training
data exposure or simply insufficient training steps.

### Important observation

Test 4 used a codepoint tokenizer and reportedly learned successfully.

This makes the tokenizer a strong experimental suspect, but it does not
prove that the tokenizer is the only problem.

Investigate the exact Test 4 configuration and compare it with the
failed runs before making conclusions.

------------------------------------------------------------------------

# PART D --- REQUIRED DEBUGGING AND EXPERIMENTS

## 6. Phase One: Full project audit

Before modifying files or starting training, inspect the existing
repository.

Identify:

-   Model implementation.
-   Encoder implementation.
-   Causal convolution implementation.
-   Streaming attention implementation.
-   CTC output head.
-   RNN-T predictor and joint network.
-   Dataset loader.
-   Audio preprocessing.
-   Feature extraction.
-   CMVN implementation.
-   Tokenizer implementation.
-   Vocabulary generation.
-   CTC loss calculation.
-   Training loop.
-   Learning-rate scheduler.
-   Gradient accumulation.
-   Validation loop.
-   Greedy decoder.
-   Beam-search decoder, if implemented.
-   Checkpoint loading and saving.
-   Streaming inference code.

Read the actual source code rather than relying on configuration files
or comments.

Create `PROJECT_AUDIT.md` containing:

1.  Current architecture.
2.  Actual training configuration.
3.  Actual tokenizer configuration.
4.  Audio preprocessing implementation.
5.  CTC loss implementation.
6.  Dataset and transcript pipeline.
7.  Streaming implementation.
8.  Checkpoint and decoder implementation.
9.  Potential failure points.
10. Evidence from source code supporting each finding.

Do not overwrite the current implementation.

## 7. Phase Two: Find the exact cause of the repeated output

This is the highest-priority task. Do not launch another full training
run until this phase is complete.

### A. CTC loss implementation

Check:

-   Correct blank token ID.
-   Correct vocabulary size.
-   Correct output tensor dimensions.
-   Correct log-softmax dimension.
-   Correct input lengths.
-   Correct target lengths.
-   Correct target padding removal.
-   Correct target token IDs.
-   No blank tokens inside targets.
-   No invalid token IDs.
-   No accidental inclusion of padding in targets.

For PyTorch `CTCLoss`, verify the expected layout `[T, B, V]`.

If model logits are `[B, T, V]`, verify that they are transformed
correctly before calculating the loss.

Check whether CTC loss uses `zero_infinity=True`. Do not use it to hide
invalid alignments.

Calculate the minimum required CTC alignment frames:

`minimum_frames = target_length + adjacent_repeated_token_pairs`

Compare this with the actual encoder output length for every training
sample.

Report the percentage of samples that have impossible CTC alignments.

### B. CTC blank-token dominance

For multiple different audio recordings, report:

-   Percentage of frames predicted as blank.
-   Most common nonblank token.
-   Number of unique predicted tokens.
-   Number of nonblank frames.
-   Prediction length.
-   Average confidence.
-   Token distribution.
-   Logit distribution.

Do not assume that a high blank percentage automatically means failure.
CTC naturally predicts blank on many frames.

Determine whether the model is learning speech representations or has
collapsed into a constant-output solution.

### C. Raw-logit comparison

Select at least five different recordings:

-   Hindi.
-   English.
-   Hinglish.
-   Short audio.
-   Long audio.

Run inference on each recording. Before decoding, compare:

-   Encoder output.
-   Raw CTC logits.
-   Softmax distributions.
-   Predicted token IDs.
-   Blank probabilities.

Determine whether raw predictions are almost identical across different
audio inputs.

Interpretation:

-   If raw logits are almost identical, investigate the encoder, input
    pipeline, masks, gradients, and model learning.
-   If raw logits differ but decoded text is always `so`, investigate
    tokenizer, ID mapping, blank handling, and decoder.

Save comparison results in a report.

### D. Dataset and transcript alignment

Randomly inspect at least 100 audio-transcript pairs.

Verify:

-   Correct audio path.
-   Correct transcript.
-   Correct language label.
-   Correct sample rate.
-   Correct duration.
-   Correct audio-transcript pairing.
-   No empty transcripts.
-   No corrupted audio.
-   No repeated or incorrect metadata rows.
-   No transcript shifted by one row.
-   No mismatch between sorted audio paths and sorted transcripts.

Listen to representative recordings if possible.

Check whether Hindi and Hinglish transcripts are preserved in their
original scripts.

### E. Audio feature pipeline

Verify:

-   Audio is actually decoded at 16 kHz.
-   Stereo-to-mono conversion is correct.
-   Resampling is real resampling, not merely changing metadata.
-   Log-Mel extraction uses the expected configuration.
-   The number of Mel bins is 80.
-   CMVN is applied consistently.
-   No NaN or infinite values.
-   No constant or nearly constant feature matrices.
-   Feature lengths match actual audio durations.
-   Training and inference use identical preprocessing.

Test multiple recordings and visualize their log-Mel features.

Check whether different audio recordings produce meaningfully different
feature matrices.

### F. Streaming masks and caches

Check:

-   Causal convolution padding.
-   Attention masks.
-   Past-context handling.
-   Chunk boundaries.
-   Convolution cache updates.
-   Attention cache updates.
-   State reset between independent recordings.
-   No accidental reuse of cached states across unrelated recordings.
-   No unintended future context.
-   Correct positional encoding behavior.

Compare offline and streaming inference on the same audio using the
intended streaming configuration. If they differ, identify why before
treating them as equivalent.

### G. Gradient and optimization diagnostics

Monitor:

-   Gradient norms.
-   Per-layer gradient norms.
-   Parameter updates.
-   NaN and infinite gradients.
-   Weight changes after optimizer steps.
-   Learning rate at every optimizer update.
-   Optimizer state.
-   Gradient clipping behavior.

Check whether the encoder and CTC head actually receive gradients.

Confirm that the optimizer includes all intended trainable parameters.

Check whether gradient accumulation and optimizer stepping are
implemented correctly.

## 8. Phase Three: Reproduce Test 4 before another full run

Test 4 is important because it used a codepoint tokenizer and reportedly
learned.

Locate its exact:

-   Git commit, if available.
-   Configuration.
-   Tokenizer.
-   Dataset subset.
-   Training script.
-   Learning rate.
-   Warmup.
-   Batch settings.
-   CTC loss settings.
-   Decoder.
-   Evaluation results.

Do not approximate Test 4 from memory if its configuration or logs are
available.

Create `TEST4_VS_FAILED_RUNS.md` comparing every meaningful training
setting.

Identify the smallest reproducible difference that could explain why
Test 4 learned and the new runs did not.

### Controlled experiment

Run a small experiment using:

-   Exact Test 4 codepoint tokenizer.
-   Same model architecture.
-   Same verified preprocessing.
-   Small representative subset of current V1 data.
-   Hindi, English, and Hinglish samples.
-   Fixed validation subset.

First perform a small-batch overfit test using approximately 20--50
verified audio-transcript pairs.

Disable augmentation during this test.

The model must be able to memorize these examples and produce
substantially improved training predictions. If it cannot, stop and
investigate.

Then perform an approximately 30-minute controlled experiment using Test
4 settings and the representative subset.

Compare behavior with failed 512-tokenizer runs.

Do not run multiple experiments with several simultaneous changes.

## 9. Phase Four: Tokenizer experiments

Test:

1.  Codepoint tokenizer --- reproduce Test 4.
2.  512-piece tokenizer.
3.  1,024-piece tokenizer.
4.  2,048-piece tokenizer as an optional reference.

For every tokenizer, measure:

-   Vocabulary size.
-   Character coverage.
-   Unknown-token frequency.
-   Average tokens per transcript.
-   Maximum target length.
-   Hindi coverage.
-   English coverage.
-   Hinglish coverage.
-   Adjacent repeated token frequency.
-   CTC alignment feasibility.
-   Transcript reconstruction accuracy.

A smaller tokenizer does not automatically produce a better model.

A codepoint tokenizer can improve multilingual character coverage, but
may increase sequence lengths and CTC alignment requirements.

Choose the tokenizer based on measured results.

Ensure the tokenizer used for training is exactly the same tokenizer
used for inference.

Save vocabulary, tokenizer configuration, and version with every
checkpoint.

Never silently regenerate or reorder token IDs after training starts.

## 10. Phase Five: Training configuration

Only begin full training after diagnostic experiments pass.

Keep the existing architecture initially. Do not increase the number of
layers or change model width without evidence that the existing model is
insufficient.

### Stage 1: CTC training

Train the encoder with CTC only:

-   CTC loss: enabled.
-   RNN-T loss: disabled.
-   RNN-T loss weight: 0.
-   RNN-T predictor and joint network: not used for stage 1
    optimization.

Previous configuration:

-   Peak learning rate: `0.00025`.
-   Warmup: 1,500 optimizer updates.
-   Cosine decay after warmup.
-   Final learning rate: `0.0000125`.
-   Gradient accumulation: 2.
-   Audio per microbatch: approximately 144 seconds.
-   Effective audio per update: approximately 288 seconds.
-   Maximum clip duration: 20 seconds.
-   Speed perturbation: 0.9x, 1.0x, 1.1x.
-   SpecAugment: 2 frequency masks, maximum width 27; 5 time masks,
    maximum width 5% of clip length.

Verify these settings against the actual project configuration before
training. Do not blindly apply them if tokenizer or target lengths make
the batch infeasible.

Scheduler steps must advance per optimizer update, not per microbatch.

### Learning-rate experiments

Do not assume the previous learning rate is correct just because it was
used before.

After diagnosing the collapse, use controlled experiments to compare
stable learning rates if necessary:

-   0.0001
-   0.0002
-   0.00025

Do not run all simultaneously.

Compare validation loss, CER, WER, gradient behavior, and output
diversity.

Do not use a high learning rate simply to make loss decrease faster.

### Augmentation

Initially disable augmentation for debugging and overfit tests.

For normal training, use existing speed perturbation and SpecAugment
after confirming that the model learns without augmentation.

Do not add MUSAN noise mixing automatically. Introduce noise
augmentation only if evaluation demonstrates a real need for
noisy-environment robustness.

## 11. Phase Six: Validation and accuracy evaluation

Do not judge model quality from training loss alone.

Build a reliable validation pipeline.

Evaluate separately:

-   Hindi CER and WER.
-   English CER and WER.
-   Hinglish CER and WER.
-   Macro-average CER and WER.
-   Overall CER and WER.

Use consistent, documented text normalization.

For Hindi, handle Unicode normalization and Devanagari characters
correctly.

For English, document case, punctuation, and number normalization.

For Hinglish, preserve meaningful script differences and code-switching.
Do not normalize away genuine recognition errors.

Report normalized and, where useful, raw-text evaluation.

Check that the validation set contains enough samples from each
language.

Include reference transcript, predicted transcript, language, CER, WER,
audio duration, and prediction confidence or relevant decoding
diagnostics.

Maintain a fixed evaluation set across experiments. Do not change the
validation set to make a model appear better.

### Output diversity checks

At every evaluation checkpoint, calculate:

-   Number of unique transcripts.
-   Most frequent predicted transcript.
-   Most frequent predicted token.
-   Percentage of samples with identical output.
-   Percentage of empty outputs.
-   Percentage of one-token outputs.

A model that produces the same sentence for every recording must be
classified as collapsed, regardless of training loss.

## 12. Phase Seven: Checkpointing and recovery

Save checkpoints containing:

-   Model weights.
-   Optimizer state.
-   Scheduler state.
-   Current optimizer update.
-   Epoch.
-   Tokenizer vocabulary.
-   Tokenizer configuration.
-   Model configuration.
-   Random number generator states.
-   Training configuration.

Save checkpoints at important early updates and periodically thereafter.

Suggested checkpoints:

-   500 updates.
-   1,000 updates.
-   1,500 updates.
-   3,000 updates.
-   5,000 updates.
-   Every 5,000 updates thereafter.

Preserve the best checkpoint according to validation performance.

Support reliable resume training.

Never overwrite the only good checkpoint.

## 13. Phase Eight: Stage 2 --- Hybrid RNN-T + CTC

Do not start stage 2 until stage 1 produces meaningful transcription
quality.

Start stage 2 from the best stage-1 checkpoint.

Train with:

`Total loss = lambda_ctc * CTC loss + lambda_rnnt * RNN-T loss`

Use a controlled schedule for introducing RNN-T training.

Investigate:

-   Predictor input and target alignment.
-   Blank token handling.
-   Joint network dimensions.
-   RNN-T sequence lengths.
-   RNN-T loss implementation.
-   Encoder gradient flow.
-   Predictor initialization.
-   Stability of joint training.

Do not assume adding RNN-T automatically improves accuracy.

Compare:

1.  CTC-only model.
2.  Hybrid CTC + RNN-T model.

Keep CTC as a fallback output if it performs reliably.

Use a properly validated RNN-T decoder for the main output only if it
demonstrates improved recognition quality.

## 14. Phase Nine: Use 60db.ai as teacher and evaluator

Investigate available 60db.ai resources and document exactly what is
accessible.

Use them for:

-   External evaluation.
-   Transcript comparison.
-   Error analysis.
-   Pseudo-label generation, where appropriate.
-   Training-data enrichment, where licensing permits.

For teacher-generated transcripts:

1.  Store teacher output separately.
2.  Retain original human transcripts.
3.  Measure teacher agreement.
4.  Identify low-confidence or conflicting examples.
5.  Filter poor-quality pseudo-labels.
6.  Avoid blindly replacing human ground truth.
7.  Keep teacher outputs out of validation ground truth.

The student model must remain trained from scratch.

Do not claim 60db resources were used unless their actual use is
implemented and documented.

------------------------------------------------------------------------

# PART E --- FUTURE 22-INDIAN-LANGUAGE EXPANSION

## 15. Long-term multilingual design principle

The current model is being trained on Hindi, Indian English, and
Hinglish. The long-term objective is support for 22 Indian languages.

Design the training and inference framework so that future expansion
does not require rewriting the entire project.

However, do not prematurely optimize for all 22 languages at the expense
of solving the current three-language training failure.

## 16. Multilingual tokenizer design

Design the tokenizer pipeline with future Indian-language support in
mind.

Requirements:

-   Support Unicode text.
-   Preserve original scripts.
-   Support Devanagari and Latin immediately.
-   Be extensible to all scripts required by the final 22-language
    target.
-   Handle mixed-script Hinglish.
-   Avoid hardcoded assumptions about Hindi or English.
-   Store vocabulary, token IDs, special tokens, and tokenizer
    configuration as versioned artifacts.

The tokenizer must be tested against the actual language/script list
selected for the project. Do not assume a list of scripts is complete
without checking the target language requirements.

Initially reproduce the successful Test 4 codepoint tokenizer as a
controlled baseline.

Evaluate its suitability for the future language set before making it
permanent.

Measure character coverage, unknown-token rate, average tokens per
transcript, maximum target length, CTC alignment feasibility, and
language-specific token distributions.

Do not change the tokenizer after training begins without creating a new
tokenizer version and a controlled experiment.

## 17. Language-independent dataset architecture

Create a dataset interface that supports any target language.

Each record should support fields such as:

``` json
{
  "audio_path": "audio/example.wav",
  "transcript": "नमस्ते",
  "language": "hi",
  "sample_rate": 16000,
  "speaker_id": "speaker_001",
  "duration": 3.5,
  "dataset_source": "dataset_name",
  "transcript_source": "human",
  "quality_score": null
}
```

Requirements:

-   Use standardized language identifiers, preferably BCP-47-compatible
    identifiers where applicable.
-   Do not hardcode the current three languages in the dataset loader.
-   Preserve original scripts and transcripts.
-   Support multiple dataset sources.
-   Support configurable language-specific dataset splits.
-   Validate missing, malformed, and inconsistent metadata.
-   Keep speaker identities separated across splits where possible.

## 18. Configurable multilingual training

The training pipeline must support:

-   Training with three languages initially.
-   Adding languages incrementally.
-   Training all available languages jointly.
-   Language-balanced or temperature-based sampling.
-   Configurable language sampling weights.
-   Dataset-size-aware sampling.
-   Speaker-independent validation splits.
-   Language-specific data quality checks.

Do not automatically force equal sampling across all languages.

Select sampling weights based on dataset size, quality, and validation
performance.

Log the number of samples and audio hours seen from each language.

Ensure that adding a language does not require modifying core
training-loop code.

## 19. Shared encoder design

Retain the existing shared streaming Conformer encoder initially.

Do not create separate encoders for every language unless experiments
show that a shared encoder is inadequate.

Investigate whether the shared encoder learns useful acoustic
representations across languages.

Keep the architecture configurable for future controlled experiments
involving:

-   Shared CTC output vocabulary.
-   Optional language identification.
-   Optional language-specific adapters.
-   Optional language-specific output heads.

Do not add unnecessary modules before evidence demonstrates their value.

## 20. Language identification and code-switching

The system must eventually support:

-   Language-specific transcription.
-   Mixed-language speech.
-   Code-switching within a single utterance.
-   Automatic language handling without requiring the user to manually
    select a language.

Do not assume one recording contains only one language.

Keep language identification and code-switching evaluation separate from
ordinary transcription accuracy.

Do not force language-specific decoding restrictions that prevent
legitimate code-switching.

## 21. Future expansion and catastrophic forgetting

When adding new languages:

-   Retain a representative replay dataset from previously learned
    languages.
-   Evaluate old languages before and after every expansion.
-   Monitor language-specific CER/WER regression.
-   Compare joint training with incremental training.
-   Control learning rates during fine-tuning.
-   Save checkpoints before every expansion.
-   Do not overwrite the best multilingual checkpoint.

A new language must not be considered successfully added if previously
supported languages suffer unacceptable regression.

## 22. Scalable evaluation framework

The evaluation code must automatically discover supported language
identifiers from dataset configuration.

For each language, report:

-   Number of evaluation samples.
-   Audio hours.
-   CER.
-   WER.
-   Empty-output percentage.
-   Unique-output percentage.
-   Most frequent predicted transcript.
-   Language-specific failure examples.

Also report macro-average and sample-weighted aggregate metrics.

Keep a fixed benchmark for previously supported languages.

Ensure text normalization is appropriate to each language and does not
erase meaningful script or code-switching errors.

## 23. Expansion acceptance criteria

Before adding the next language:

1.  The current three-language model must have a reproducible accuracy
    baseline.
2.  The CTC model must no longer exhibit constant-output collapse.
3.  The tokenizer must support the new language's script.
4.  Dataset quality and transcript alignment must be validated.
5.  CTC target lengths must be feasible.
6.  Training must be monitored separately for every language.
7.  Old-language performance must be checked after expansion.
8.  The new language must have a representative independent evaluation
    set.

Do not claim support for all 22 languages merely because their scripts
can be encoded by the tokenizer.

A language is supported only after it has been trained and independently
evaluated on representative speech data.

------------------------------------------------------------------------

# PART F --- STREAMING, MOBILE, AND DEPLOYMENT

## 24. Streaming and mobile optimization

After obtaining a reliable accuracy baseline:

-   Validate true chunk-by-chunk streaming.
-   Measure real-time factor.
-   Measure first-token latency.
-   Measure end-to-end latency.
-   Measure memory consumption.
-   Measure CPU and mobile inference performance.
-   Test state reset between recordings.
-   Compare streaming and offline recognition.

Explore INT8 quantization and mobile runtime export only after
establishing the unquantized accuracy baseline.

Measure the actual exported model size.

Do not claim that a 20M-parameter model will necessarily occupy exactly
20 MB on every mobile runtime.

Evaluate quantization-induced CER/WER changes.

Do not sacrifice substantial recognition accuracy just to meet a
previously discussed model-size target.

------------------------------------------------------------------------

# PART G --- REQUIRED DELIVERABLES AND EXECUTION RULES

## 25. Required reports and artifacts

Create or update:

1.  `PROJECT_AUDIT.md`
2.  `FAILURE_ANALYSIS.md`
3.  `TEST4_VS_FAILED_RUNS.md`
4.  `TOKENIZER_COMPARISON.md`
5.  `DATASET_VALIDATION_REPORT.md`
6.  `TRAINING_REPORT.md`
7.  `EVALUATION_REPORT.md`
8.  `STREAMING_EVALUATION.md`
9.  `FINAL_MODEL_CARD.md`
10. A documented language configuration for current and future language
    additions.

Also provide:

-   Corrected source code.
-   Reproducible training configuration.
-   Tokenizer artifacts.
-   Training logs.
-   Validation predictions.
-   Best checkpoint.
-   Inference example.
-   Instructions to reproduce training and evaluation.

## 26. Mandatory rules

1.  Do not start another full 497-hour training run before debugging the
    repeated-output failure.
2.  Do not assume changing the tokenizer alone will fix the issue.
3.  Do not randomly change the model architecture.
4.  Do not silently change token IDs.
5.  Do not hide impossible CTC alignments.
6.  Do not ignore dataset-transcript mismatches.
7.  Do not assume decreasing training loss proves the model has learned
    speech.
8.  Do not claim improved accuracy without measured CER/WER.
9.  Do not fabricate training results.
10. Preserve the existing working implementation and checkpoints.
11. Keep experiments reproducible.
12. Change one major variable at a time.
13. Explain every code modification and why it is necessary.
14. If an experiment fails, document the evidence and stop before
    wasting compute.
15. Never report an incomplete experiment as successful.
16. Do not claim all 22 languages are supported before training and
    evaluating them.
17. Do not compromise current debugging to add speculative multilingual
    complexity.

## 27. Strict execution order

Follow this order:

1.  Audit the existing repository.
2.  Diagnose why every recording produces `so`.
3.  Verify CTC loss, data alignment, audio features, tokenizer, and
    decoder.
4.  Reproduce the exact successful Test 4 configuration.
5.  Run the 20--50 sample overfit test.
6.  Run the small representative dataset experiment.
7.  Compare tokenizer and training configurations.
8.  Report findings and obtain approval before launching full training.
9.  Train stage 1 using CTC.
10. Validate language-specific accuracy.
11. Train stage 2 using hybrid RNN-T + CTC only after stage 1 succeeds.
12. Establish a stable three-language baseline.
13. Validate multilingual infrastructure against the future target
    scripts.
14. Add new languages incrementally with regression testing.
15. Optimize streaming and mobile deployment.

## 28. First response required before code changes

Before changing code, provide:

1.  Your understanding of the existing architecture.
2.  The most likely failure points based on actual source-code evidence.
3.  The files inspected.
4.  The exact differences between Test 4 and the failed runs.
5.  The diagnostic experiments proposed.
6.  Expected output and pass/fail criteria for each experiment.
7.  Any current design choices that would block future 22-language
    expansion.
8.  A minimal plan to make the pipeline language-independent without
    destabilizing current training.

**Do not begin full training yet.**

The goal is not merely to make the loss decrease. The goal is to build a
multilingual streaming ASR model that correctly recognizes different
Hindi, English, and Hinglish recordings now, and can be expanded
systematically to 22 Indian languages without unacceptable regression.
