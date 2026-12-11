# Claude Code Build Specification: High-Accuracy, Lightweight Multilingual Streaming STT

## 1. Mission

Build and train a **multilingual Speech-to-Text (STT) system from random initialization** for the client project.

The system must:

- Transcribe speech accurately across the languages genuinely represented in the approved 60db.ai dataset.
- Support **real-time streaming transcription**, including incremental partial results while a person is speaking.
- Run on Android, iOS, Windows/Linux laptops, and cloud servers.
- Be optimized for mobile CPU, memory, latency, battery, and installation size.
- Use approved **60db.ai audio and transcript data** for training.
- Use approved **60db.ai teacher models** as teachers and independent evaluation/reference systems, where the actual 60db.ai products and APIs support those roles.
- Preserve accuracy as the primary quality constraint. **Do not reduce accuracy merely to hit a model-size target.** Optimize only when measured accuracy remains within the agreed acceptance limits.

This is an engineering specification, not permission to assume undocumented 60db.ai APIs, model names, data formats, licenses, or capabilities.

---

## 2. Non-negotiable rules

1. **Train the student STT model from random initialization.** Do not initialize it from Whisper, wav2vec 2.0, HuBERT, WavLM, Moonshine, IndicConformer, or another pretrained ASR checkpoint.
2. Do not copy or load pretrained teacher weights into the student model.
3. 60db.ai teacher models may be used for:
   - Producing candidate transcripts for audio that has no transcript, if permitted.
   - Comparing the student transcript against teacher output.
   - Finding likely errors, difficult samples, and language-specific weaknesses.
   - Generating teacher targets or soft targets for knowledge distillation, if supported and permitted.
   - Evaluation and benchmarking as reference systems.
4. **Teacher output is not ground truth.** Never silently replace human-verified transcripts with teacher-generated transcripts. Keep original labels, teacher hypotheses, corrected labels, and provenance separately.
5. Do not claim that a teacher is an independent evaluator if it was used to create the training labels for the same evaluation examples.
6. Keep the test set isolated. Do not use test transcripts, teacher outputs on the test set, or test metrics to tune training repeatedly. Use validation data for model selection; use the test set for final reporting.
7. Do not invent 60db.ai endpoints, SDK methods, credentials, model names, data paths, or API response schemas. Inspect official documentation and the accessible repository/source first.
8. Do not expose API keys or secrets in source code, logs, notebooks, Git commits, or this Markdown file. Use environment variables or a local `.env` file excluded by `.gitignore`.
9. Preserve original dataset files. Never overwrite, rename, or delete source data.
10. Do not begin expensive full training until the data audit, split validation, small overfit test, and pipeline checks pass.
11. Do not report fabricated WER, CER, latency, model size, or accuracy.
12. Do not promise a particular accuracy or 10–15 MB package size before measuring it.
13. Keep a record of all experiments, configurations, random seeds, dataset versions, and model artifacts.
14. Do not silently discard a language, speaker group, accent, or difficult recording to improve the headline metric.

---

## 3. First task: inspect the project and 60db.ai resources

Start with a read-only audit. Do not start training or make destructive changes.

### 3.1 Inspect the development environment

Record:

- Operating system and Python version.
- CPU model and available logical cores.
- RAM.
- GPU model, VRAM, CUDA/ROCm availability, and driver versions if present.
- Available disk space.
- Whether the environment is local, cloud, or both.

Choose dependencies and training settings based on detected hardware. Do not assume that a CUDA GPU is available.

### 3.2 Identify the exact 60db.ai resources

The project owner intends to use 60db.ai data and models. Determine precisely what is available:

- Official 60db.ai documentation and product names.
- Dataset access method: public download, private download, API, SDK, object storage, or repository.
- Dataset license and permitted uses, including commercial client training.
- Whether the data includes paired audio and verified transcripts.
- Whether speaker IDs, language labels, dialect/accent labels, timestamps, and recording metadata are available.
- Actual audio formats, sample rates, channel counts, durations, and file naming conventions.
- Teacher model names, supported languages, API/SDK access, input limits, output format, timestamps, confidence scores, and streaming support.
- Rate limits, costs, concurrency limits, retention rules, privacy restrictions, and data residency requirements.
- Whether teacher inference outputs may be stored and used for training/distillation.
- Whether 60db.ai permits evaluation and benchmarking against its models.

Use only documented, authorized access. If access requires a key, ask the user to configure it securely. Never ask the user to paste secrets into source files or commit them.

### 3.3 Stop and ask for missing information

If the 60db.ai source, documentation, access credentials, license, transcript availability, or teacher-model permissions cannot be verified, stop at the audit stage and produce a clear report of what is missing. Do not guess.

If the repository contains a TTS application or voice-cloning references, do not treat those assets as an STT dataset automatically. A voice-reference audio clip plus a short reference phrase is not necessarily a complete, verified transcription example.

---

## 4. Dataset requirements and audit

Use the authorized 60db.ai dataset as the training-data source. The currently expected dataset size is approximately 30 hours, but verify the actual total.

### 4.1 Required paired examples

Each training example should have:

- Audio recording.
- Accurate transcript aligned to that recording.
- Language identifier.
- Speaker identifier, if available.
- Stable sample ID.
- Source/provenance information.
- Optional accent, dialect, domain, noise, and recording-condition labels.

If transcripts are absent or incomplete, do not pretend the audio is supervised training data. Report the gap and propose an authorized labeling workflow. Teacher-generated transcripts must be marked as pseudo-labels and quality-controlled.

### 4.2 Produce a dataset audit report

Report:

- Total audio duration and number of clips.
- Duration by language and speaker.
- Language distribution and imbalance.
- Transcript coverage and empty/missing labels.
- Audio sample-rate and channel distributions.
- File formats and bit depths.
- Corrupt, silent, clipped, truncated, or unusually noisy files.
- Duplicate and near-duplicate audio.
- Duplicate transcripts where suspicious.
- Extremely short/long clips.
- Speaker overlap across proposed splits.
- Audio/transcript mismatches and unsupported characters.
- Whether each language has enough examples for a meaningful evaluation.

Do not infer language solely from a filename. Verify labels and flag uncertain cases.

### 4.3 Dataset splits

Create reproducible train/validation/test splits:

- Start with 80% train, 10% validation, 10% test only if the data volume and speaker distribution make this reasonable.
- Prefer speaker-disjoint splits when speaker IDs exist.
- Prevent near-duplicate recordings and segments from crossing splits.
- Keep every supported language represented in validation and test where data permits.
- Report the number of hours, clips, speakers, and language distribution in each split.
- Freeze the test split before model development.

If 30 hours is spread across many languages, calculate the hours per language. Clearly warn the user if the available hours per language are too small to support the requested accuracy.

---

## 5. Audio standardization: compare 16 kHz and 24 kHz

Do not discard or modify original audio. Preserve source files and create derived processed files.

### 5.1 Initial standard format

Use **16 kHz, mono, PCM WAV** as the first baseline because it reduces input data and compute for mobile inference. This is a starting hypothesis, not a claim that 16 kHz is always more accurate.

### 5.2 Fair sample-rate experiment

Before locking the final sample rate:

1. Inspect the source audio sample rates and channels.
2. Build a reproducible preprocessing pipeline for 16 kHz mono.
3. If the source quality and compute budget permit, build a comparable 24 kHz mono experiment.
4. Keep architecture capacity, data splits, training steps, augmentation policy, and evaluation procedure as comparable as possible.
5. Evaluate overall and per-language WER/CER, streaming latency, CPU, RAM, and model size.
6. Select the sample rate using measured accuracy and deployment performance.
7. If 24 kHz gives a meaningful accuracy improvement, prefer it unless the measured mobile cost violates a hard deployment constraint. If 16 kHz is statistically comparable, prefer the more efficient option.

Use a proper band-limited anti-aliasing resampler. Never change sample rate by simply dropping samples. Do not alter pitch or playback speed during resampling.

### 5.3 Audio pipeline

Implement and test:

- Decode supported source formats.
- Convert to mono using a documented channel-mixing method.
- Resample consistently.
- Validate sample values, clipping, silence, and duration.
- Optional loudness normalization only if experiments show it helps and it does not damage natural speech dynamics.
- Save sample rate, channel count, preprocessing version, and source ID in metadata.

Do not use the model's training preprocessing in a different way at inference time.

---

## 6. Text normalization and multilingual tokenization

This project may contain Indian languages and scripts. Do not assume the exact language list; derive it from verified metadata and confirm with the project owner.

Implement language-aware text normalization:

- Unicode normalization with a documented policy.
- Preserve meaningful diacritics, vowel signs, nasalization, nukta, conjuncts, and script-specific distinctions.
- Normalize whitespace and punctuation carefully.
- Do not transliterate all languages into Latin script unless explicitly required.
- Do not remove meaningful characters to improve scores.
- Keep raw transcript and normalized transcript separately.
- Record every normalization rule and evaluate both raw/standardized metrics where useful.

Start with a shared multilingual grapheme/subword vocabulary only after inspecting the scripts. For Indic scripts, use a Unicode grapheme-cluster-aware approach; do not split blindly by Unicode code point if that separates combining marks from their base characters.

The CTC vocabulary must include a blank symbol and appropriate unknown/space/punctuation handling. Build vocabulary from training transcripts only, never from validation/test transcripts.

---

## 7. Student model: train from scratch

### 7.1 Baseline architecture

Implement a compact streaming acoustic model in PyTorch, initialized randomly:

**Log-Mel features → causal/streamable DS-CNN encoder → unidirectional GRU → linear projection → CTC**

Initial architecture ranges to investigate, not fixed final choices:

- 16 kHz mono baseline; compare 24 kHz if justified.
- 40 or 80 log-Mel bins; benchmark rather than assume.
- 25 ms analysis window and 10 ms feature hop as an initial configuration.
- A small stack of depthwise-separable convolution blocks.
- Approximately 64–128 channels in the initial CNN experiments.
- One or two unidirectional GRU layers.
- Hidden dimension approximately 128–256.
- CTC output over the verified multilingual token vocabulary.

Keep the model causal for real-time streaming. Do not put a bidirectional recurrent layer in the streaming path because it requires future context. If limited lookahead is tested, explicitly measure and document its latency.

### 7.2 Architecture selection

Do not choose a tiny architecture solely because it is small. Run controlled experiments across a few capacity settings. Select the smallest model that meets the agreed per-language quality and streaming requirements.

If the DS-CNN + GRU baseline fails accuracy targets, investigate a compact causal Conformer or another efficient streaming architecture, still trained from random initialization. Explain the accuracy/latency/size trade-offs before changing the architecture.

### 7.3 Correct CTC implementation

Verify:

- Correct input and target lengths.
- Correct blank ID.
- Correct padding and masking.
- No invalid target lengths.
- Stable loss behavior.
- Correct greedy decoding and repeated-token collapse.
- Correct handling of blank tokens.
- Correct text reconstruction for each script.

Create unit tests for tokenizer, feature extraction, CTC length calculations, decoding, and streaming/offline equivalence.

---

## 8. 60db.ai teacher models: teacher, evaluator, and distillation

Use 60db.ai models only through their documented and authorized interfaces. First establish what each model actually does. Do not assume every 60db.ai model is an ASR model.

### 8.1 Roles must be separated

For each available 60db.ai model, document:

- Exact model name/version.
- Whether it is ASR/STT, language identification, speech quality, speaker, or another model.
- Supported languages and accents.
- Whether it accepts complete recordings or streaming chunks.
- Whether it returns text, timestamps, confidence, or other scores.
- Whether its output may legally be stored and used for distillation.
- Known limitations and API cost.

Only a 60db.ai speech-recognition model can be used as an ASR transcript teacher or transcript evaluator. Other model types may support other clearly defined evaluation tasks but must not be misrepresented as ASR evaluators.

### 8.2 Teacher transcript generation

For samples with missing transcripts, if authorized:

1. Run the 60db.ai ASR teacher.
2. Save the original teacher hypothesis and metadata separately.
3. Do not overwrite original human transcripts.
4. Mark the result as machine-generated.
5. Use confidence, agreement across permitted teachers, language checks, and human review where possible.
6. Exclude or down-weight uncertain pseudo-labels rather than treating them as verified truth.
7. Maintain an auditable record of teacher model version and inference settings.

### 8.3 Knowledge distillation

If permitted by 60db.ai terms and technically supported:

- Train the student from random initialization.
- Use the teacher's text hypotheses or soft distributions as additional supervision.
- Prefer soft-target/logit distillation only if the teacher API actually exposes compatible probabilities/logits and the usage rights permit it.
- If only text hypotheses are available, use carefully filtered pseudo-labels as an auxiliary training source; do not call this logit distillation.
- Keep human-verified labels as the highest-quality supervision.
- Compare student-only training against student-plus-teacher supervision on the same fixed validation set.
- Never use teacher weights to initialize the student.

### 8.4 Teacher evaluation

Use teacher models as comparison systems, not as the sole definition of truth.

- Evaluate student and teacher outputs against the same human-verified reference transcripts.
- Compare WER/CER by language, accent, speaker group, noise condition, and domain.
- Track teacher version and configuration.
- Do not compare raw teacher output to student output and call agreement “accuracy.”
- If a teacher was used to pseudo-label a training sample, do not use that same teacher output as the reference truth for that sample's evaluation.
- Keep the held-out human-labeled test set independent of teacher-generated training labels.

If no independent, human-verified test transcripts exist, report that reliable accuracy evaluation is not yet possible and request labeling.

---

## 9. Training strategy

Use PyTorch and a reproducible experiment configuration.

### 9.1 Before full training

Run these gates in order:

1. Data audit completed.
2. Dataset access and license confirmed.
3. Transcript quality checked.
4. Train/validation/test splits frozen.
5. Audio preprocessing unit tests pass.
6. Tokenizer and decoder tests pass.
7. Model forward pass and CTC loss pass.
8. A tiny batch can be deliberately overfit, demonstrating that the pipeline can learn.
9. A short baseline run completes without NaNs, memory errors, or data leakage.

Do not start a long run until all gates pass.

### 9.2 Training implementation

Implement:

- AdamW or another justified optimizer.
- Learning-rate warmup and decay.
- Gradient clipping.
- Mixed precision only when supported and numerically stable.
- Gradient accumulation if memory is limited.
- Checkpointing and resume.
- Early stopping based on validation metrics.
- Best-checkpoint selection.
- Per-language and aggregate metrics.
- Reproducible random seeds.
- Training logs and experiment metadata.

Choose batch size based on measured hardware and sequence lengths. Do not hardcode a GPU requirement.

### 9.3 Avoid overfitting

30 hours is a limited amount of speech for multilingual from-scratch training. Do not promise high general-purpose accuracy without evidence. Use speaker-disjoint evaluation, controlled augmentation, regularization, and early stopping. Report the limits of each language's training hours.

Possible training-only augmentation, each tested for benefit:

- Small speed perturbations.
- Background noise at realistic levels.
- Room impulse/reverberation.
- Gain variation.
- SpecAugment.

Do not apply augmentation to validation or test data. Do not use transformations that distort phonemes or language-specific cues.

---

## 10. Real-time streaming requirements

The model must produce partial text while the user is speaking.

Implement:

- Chunked audio ingestion.
- Persistent recurrent hidden state across chunks.
- Cached convolution context across chunks.
- Incremental CTC decoding.
- Finalization of stable tokens without repeatedly processing the entire audio history.
- Correct reset behavior between utterances and sessions.
- Handling for silence, pauses, end-of-stream, and interrupted connections.
- A documented chunk-size and latency configuration.

Benchmark several chunk durations, for example 160 ms, 320 ms, and 640 ms. Choose based on accuracy and latency. Do not assume smaller chunks always improve user experience.

Measure:

- First partial transcript latency.
- Partial update latency.
- Final transcript latency after end of speech.
- Real-time factor (RTF).
- CPU utilization.
- Peak RAM.
- Stability during long sessions.
- Streaming/offline transcript consistency.

The streaming path must not use future audio unless a documented lookahead is explicitly configured and its added latency is measured.

---

## 11. Accuracy is the primary acceptance gate

**Accuracy must not be sacrificed just to reduce model size.** Establish numerical targets with the client/project owner before claiming success.

At minimum, report:

- WER by language.
- CER by language.
- Macro-average across languages so high-volume languages do not hide poor low-volume results.
- Micro-average across all examples.
- Raw and normalized metrics with normalization rules documented.
- Results by accent/speaker/noise/domain when labels permit.
- Confidence intervals or repeated-run variability where practical.
- Human-reviewed error samples and common error categories.

For multilingual Indian scripts, CER is especially useful alongside WER. Explain that WER and CER are not directly interchangeable.

Create a fixed evaluation harness so every experiment uses the same test data and scoring rules.

Do not select the best model based only on one overall score. Define per-language minimum quality thresholds with the client. A language failing its threshold must be clearly reported; do not hide it inside an aggregate score.

---

## 12. Compression and mobile optimization

Only optimize after establishing a strong accuracy baseline.

Evaluate in this order:

1. Export without changing model weights.
2. Verify output equivalence between PyTorch and exported runtime.
3. Benchmark FP32 and FP16 where supported.
4. Evaluate INT8 quantization, including calibration and representative data.
5. Consider structured pruning or architecture changes only with retraining and full reevaluation.
6. Consider INT4 only if the target runtime and hardware support it and accuracy remains acceptable.

For every optimization, record:

- Model file size.
- Complete application/package size.
- Runtime/dependency size.
- Peak RAM.
- CPU latency and RTF.
- Battery/thermal behavior where measurable.
- Overall and per-language WER/CER before and after optimization.

A 3–5 million parameter model has approximately 3–5 MB of raw INT8 weights, but this is not the same as the complete deployed package. Runtime libraries, tokenizer, metadata, and other files add overhead.

Treat 10–15 MB as an aspirational package target, not a reason to accept a major accuracy loss. If the model cannot meet both accuracy and size requirements, report the trade-off and ask the client which constraint can change.

---

## 13. Deployment targets

Use a shared, tested inference contract across platforms.

- **Android:** evaluate ONNX Runtime Mobile or another supported mobile runtime.
- **iOS:** evaluate Core ML or ONNX Runtime based on operator support and measured performance.
- **Windows/Linux:** ONNX Runtime or a suitable native runtime.
- **Cloud:** a service such as FastAPI with WebSocket streaming, if appropriate.

Do not assume an export is compatible. Verify all operators, dynamic shapes, streaming state handling, quantized kernels, and output equivalence on real target devices.

Provide:

- Offline on-device inference where the device deployment permits it.
- Streaming API and documented chunk protocol.
- Common tokenizer and normalization behavior.
- Model/version metadata.
- Error handling and cancellation.
- Sample client code and deployment instructions.

Do not upload private client audio to external services unless the owner has explicitly authorized it and the data terms permit it.

---

## 14. Suggested project structure

Adapt to the existing repository instead of overwriting it blindly.

```text
stt-project/
├── README.md
├── CLAUDE.md
├── .env.example
├── .gitignore
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   ├── training.yaml
│   └── evaluation.yaml
├── data/
│   ├── raw/                 # original data; do not modify
│   ├── manifests/
│   ├── processed/
│   └── splits/
├── docs/
│   ├── data_audit.md
│   ├── 60db_integration.md
│   ├── architecture.md
│   ├── evaluation.md
│   └── deployment.md
├── src/
│   ├── data/
│   ├── audio/
│   ├── text/
│   ├── models/
│   ├── losses/
│   ├── decoding/
│   ├── teachers/
│   ├── training/
│   ├── evaluation/
│   ├── streaming/
│   └── deployment/
├── tests/
├── scripts/
├── experiments/
└── artifacts/
```

Do not commit raw audio, private transcripts, credentials, or large model files unless the owner explicitly requests and approves it. Follow the dataset license and client data-handling policy.

---

## 15. Required documentation and deliverables

Produce and maintain:

1. `docs/data_audit.md` — dataset inventory, language hours, label quality, issues, and splits.
2. `docs/60db_integration.md` — verified data/teacher interfaces, permissions, model names, limitations, and costs.
3. `docs/architecture.md` — architecture decisions and alternatives.
4. `docs/evaluation.md` — metrics, normalization, test protocol, and results.
5. `docs/deployment.md` — supported platforms and measured device performance.
6. Reproducible training and evaluation scripts.
7. Unit and integration tests.
8. Training checkpoints and experiment configurations.
9. Exported model and tokenizer artifacts.
10. A final report comparing accuracy, model size, latency, RAM, and per-language performance.

The final report must distinguish measured results from estimates and list unresolved limitations.

---

## 16. Claude Code execution phases

Work in phases. At the end of each phase, summarize files changed, tests run, findings, blockers, and ask for approval before proceeding to the next phase.

### Phase 1 — Read-only discovery and audit

- Inspect the existing repository and hardware.
- Verify the 60db.ai dataset and teacher-model documentation/access.
- Inspect a small sample of data without changing it.
- Produce a data inventory and identify missing requirements.
- Do not train or download large data until access, license, and storage are confirmed.

**Stop for user approval.**

### Phase 2 — Data ingestion and validation

- Implement documented data access.
- Create manifests and integrity checks.
- Validate audio/transcript pairs.
- Build leakage-safe splits.
- Produce the dataset audit report.

**Stop for user approval.**

### Phase 3 — Preprocessing and baseline pipeline

- Implement audio and text processing.
- Compare 16 kHz and 24 kHz preprocessing where feasible.
- Add unit tests.
- Build the first small random-initialized DS-CNN + unidirectional GRU + CTC model.
- Complete the tiny-batch overfit test.

**Stop for user approval.**

### Phase 4 — Baseline training and evaluation

- Train controlled baseline experiments.
- Evaluate per language on validation data.
- Inspect errors and overfitting.
- Establish measured accuracy and performance baseline.

**Stop for user approval.**

### Phase 5 — 60db.ai teacher integration

- Integrate only verified and authorized teacher APIs.
- Preserve teacher output provenance.
- Create a quality-control workflow for pseudo-labels.
- Test whether teacher supervision improves validation accuracy.
- Do not contaminate the test set.

**Stop for user approval.**

### Phase 6 — Accuracy improvement

- Investigate errors by language and category.
- Improve data quality, sampling, tokenizer, model capacity, loss, augmentation, and decoding.
- Compare alternative from-scratch causal architectures if needed.
- Select by per-language validation performance, not model size alone.

**Stop for user approval.**

### Phase 7 — Streaming implementation

- Add chunked inference and state caching.
- Test chunk boundaries, pauses, resets, and long streams.
- Measure latency and streaming/offline consistency.

**Stop for user approval.**

### Phase 8 — Optimization and deployment

- Export and verify model.
- Quantize and benchmark.
- Test on representative Android, iOS, and laptop hardware.
- Keep only optimizations that pass the agreed accuracy gates.
- Document any unsupported platform or operator.

**Stop for user approval.**

### Phase 9 — Final validation and handover

- Run the frozen test evaluation once for final reporting.
- Produce per-language quality and device performance reports.
- Deliver reproducible code, configurations, documentation, and artifacts.
- Clearly list limitations and next steps.

---

## 17. Definition of done

The project is not complete until:

- The student model is demonstrably trained from random initialization.
- Training uses authorized 60db.ai data with verified labels or clearly marked, quality-controlled pseudo-labels.
- Teacher models are integrated only in documented and permitted roles.
- No test-set leakage is detected.
- Per-language WER/CER are reported on human-verified held-out references.
- Real-time streaming works and latency is measured.
- Mobile and laptop deployment are tested on actual target hardware or explicitly marked unverified.
- Model size, full package size, RAM, CPU, and latency are measured.
- Quantization/compression has not silently compromised agreed accuracy thresholds.
- All code, data handling, and model artifacts are reproducible and documented.

## 18. First instruction to Claude Code

**Begin with Phase 1 only.** Inspect the repository and available hardware, identify the exact 60db.ai dataset and teacher-model resources, and produce a read-only audit report. Do not begin model training, make assumptions about 60db.ai, download large files, expose secrets, or modify/delete source data. Ask the project owner for any missing documentation, permissions, language list, or acceptance thresholds. Wait for explicit approval before Phase 2.
