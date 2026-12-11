# Project Status: Lightweight Streaming STT for Indian Languages

**Last updated:** 2026-12-01
**Current phase:** Phase 2 (Data ingestion and validation), in progress. Data is downloading.
**Governing document:** `CLAUDE_CODE_STT_BUILD_SPEC.md`

---

## 1. Goal

Build a speech-to-text (STT) model that:

- is **trained from scratch** (no pretrained weights such as Whisper or wav2vec),
- **streams**: it shows partial text while the person is still speaking,
- is **small and fast** enough for Android, iOS, laptops and cloud,
- puts **accuracy first**; size is reduced only if accuracy stays acceptable.

**Long-term target:** 22 Indian languages, plus English and code-switched speech.
**First pilot:** Hindi, English, and Hindi+English (Hinglish), to prove the pipeline before scaling up.

---

## 2. Key decisions so far

| # | Decision | Why |
|---|---|---|
| 1 | Use **public Hugging Face datasets** instead of a 60db.ai dataset | No 60db.ai STT dataset exists (Phase 1 finding). |
| 2 | **English:** `MLCommons/peoples_speech` (`clean` config only) | Large, varied, 16 kHz, CC-BY (commercial use allowed with attribution). |
| 3 | **Hindi:** `ai4bharat/Shrutilipi` (original, gated) | Clear CC-BY-4.0 license. The Paytm mirror's license is "unknown". |
| 4 | **Hinglish:** `dianavdavidson/MUCS-Hinglish` | Real code-switched speech, speaker IDs, official benchmark test set, CC-BY-4.0. |
| 5 | **Rejected:** `english_dialects`, `parakeet-hindi-asr`, `agarwalayushi/hinglish`, Paytm Shrutilipi mirror | Too narrow, unknown origin, license problems, or overlap with MUCS (details in §4.3). |
| 6 | **Smaller pilot** (about 20–30 h per language instead of 50 h) | The internet connection is slow (128–700 KB/s). |
| 7 | Raw data stored on **D:\STT-60db-data** | D: has 141 GB free. Raw files are never modified. |

---

## 3. Phase 1: Discovery and audit (complete)

**Output:** `docs/phase1_audit.md`

### What was checked

| Area | Result |
|---|---|
| **Laptop** | Ryzen 7 4800H, 16 GB RAM, **RTX 3050 with 4 GB VRAM** (CUDA works), Windows 11. Fine for the pilot, too small for 22-language training. |
| **60db.ai teacher model** | `60db-stt-v01` (Garuda) was tested live with 15 s of audio. It returns text and segment confidence only, **no logits**, so it can give pseudo-labels but not true distillation. It covers only **12 Indic languages**. |
| **60db.ai terms** | They don't say whether outputs may be used to train another model. **Written permission is needed** before using Garuda as a teacher. |
| **60db.ai dataset** | **None found.** That led to decision 1. |
| **Candidate datasets** | All 6 links were inspected through the Hugging Face API without bulk downloads: license, size, splits, sample rate, transcript samples. |

### How datasets were inspected

- `scripts/phase1_dataset_probe.py` fetched sizes, splits, duration statistics and 100 sample transcripts per dataset from the Hugging Face API.
- **2 audio clips per dataset** (a few hundred KB) were checked with `ffprobe` for sample rate, channels and bit depth.
- Results are saved in `experiments/phase1_dataset_audit/`.

---

## 4. Findings about the data

### 4.1 Selected datasets

| Language | Dataset | Full size | Audio | Speaker IDs | Labels |
|---|---|---|---|---|---|
| English | People's Speech (`clean`) | ~5,800 h | 16 kHz mono | ❌ (grouped by source recording instead) | Aligned automatically, somewhat noisy |
| Hindi | Shrutilipi (Hindi) | ~1,350 h (734,675 clips) | 16 kHz mono | ❌ (grouped by file instead) | Mined from All India Radio news, noisy |
| Hinglish | MUCS 2021 | 89.9 h train + 5.2 h test | 16 kHz mono | ✅ 251 train / 30 test speakers | Lecture transcripts |

### 4.2 Problems found (and how they'll be handled)

| Problem | Handling |
|---|---|
| People's Speech **train spells out numbers** ("nineteen ninety") but **test uses digits** ("1960s") | One shared number rule for all data before scoring. |
| Shrutilipi has **typos and broken characters** (e.g. "नटवर्क") | Flagged in the audit. Possible filtering in Phase 3 and 6. |
| MUCS writes the same English word in **either script** ("linux" / "लिनक्स") | Report a transliteration-tolerant score alongside the raw score. |
| MUCS precomputed ratio columns have **impossible values** (ratio 2.5, negative counts) | Ignored and recomputed. |
| Shrutilipi Hindi has **no test split and no speaker IDs** | Split by **file**: 1 test file, 1 validation file, 3 training files. The remaining speaker-overlap risk is documented. |
| `agarwalayushi/hinglish` **contains MUCS material** | Excluded completely, so it can't leak into the test set. |
| All three datasets are **16 kHz only** | The spec's 16 vs 24 kHz comparison **cannot be done fairly** (upsampling adds no information). This will be documented, not faked. |

### 4.3 Why the other datasets were rejected

| Dataset | Reason |
|---|---|
| `ylacombe/english_dialects` | Only 31 h of read sentences in British accents, 48 kHz, CC-BY-SA. |
| `ketav/parakeet-hindi-asr` | Hindi sources unnamed (license can't be verified), garbled text encoding, built for fine-tuning a pretrained model (not allowed). |
| `agarwalayushi/hinglish` | Overlaps MUCS, includes synthetic TTS voices, several sources with unclear licenses. |
| `Paytmlabs/S2R_Shrutilipi_hindi` | License "unknown". The original AI4Bharat version is used instead. |

---

## 5. Phase 2: Data ingestion and validation (in progress)

### 5.1 Done

| Step | Status | Details |
|---|---|---|
| Project folder structure | ✅ | `configs/`, `data/`, `src/`, `tests/`, `scripts/`, `experiments/`, `artifacts/`, following spec §14. |
| Python environment | ✅ | `.venv` (Python 3.11) with datasets, pyarrow, soundfile, jiwer, pytest. PyTorch comes in Phase 3. |
| Data config | ✅ | `configs/data.yaml`: dataset versions pinned to exact commits, fixed random seed 1234. |
| Hugging Face access | ✅ | Read token in `.env` (never printed or logged). Gated Shrutilipi access verified. |
| Text normalizer + tests | ✅ | `src/text/normalize.py`. **6 tests pass.** Fixed a bug that would have deleted Hindi vowel signs and the virama (्). |
| Download script | ✅ | `scripts/phase2_download.py`: retries, resumes after dropouts, records a SHA-256 for every file. |
| Manifest builder | ✅ written, ✅ tested on real data | Decoded 1,568 MUCS clips (2.96 h) in 2.7 s. All 16 kHz mono, no empty texts. |
| Split builder | ✅ written | `scripts/phase2_make_splits.py` (rules in §5.3). |

### 5.2 Downloading now: minimal set first (decided 2026-12-01)

The full pilot is not needed to build the pipeline. Data is downloaded in two steps:

- **Step 1, minimal set (now):** about 2.7 GB left. Phases 2 and 3 run on this.
- **Step 2, the rest of the pilot:** downloaded in the background later, then added.

**Why adding data later is safe:**
- The **test files are fixed now** and never change.
- After every data addition, the leakage checks are re-run against the same frozen test set.
- The tokenizer is rebuilt from training text only.

| Dataset | Step 1 (minimal) | Step 2 (rest) | Status |
|---|---|---|---|
| Hinglish (MUCS) | official test (2 files) + 1 train file | 7 more train files | Test ✅ done; train file in progress |
| Hindi (Shrutilipi) | 1 test + 1 validation + 1 train file | 2 more train files | In progress |
| English (People's Speech) | 1 test + 1 validation + 1 train file | 1 more test + 2 more train files | Queued |

**Time:** Step 1 takes about **1–3 hours once the internet is stable**. On 2026-12-01 around 18:00 the connection was nearly down (11 s to connect, google.com not loading). The downloader retries automatically for about 3 hours before giving up.

### 5.3 How the splits will be built

1. **Quality filters.** Remove clips that are undecodable, have empty text, are shorter than 0.5 s, longer than 20 s (train) or 60 s (eval), or near-silent (below −55 dBFS).
2. **English.** Train comes from the train files. Validation (~3 h) and test (~5 h) come from the official validation and test files, chosen by **whole source recordings**. Any recording used in validation or test is removed from train.
3. **Hinglish.** Test is the **official MUCS test set**. Its speakers are removed from train if they appear there. Validation (~3 h) is made of **whole speakers** taken from train.
4. **Hindi.** Split **by file** (see §4.2). Validation ~3 h, test ~5 h.
5. **Leakage checks:**
   - identical audio (hash match) between train and validation/test → removed from train;
   - identical long transcripts between train and validation/test → removed from train;
   - duplicate audio inside train → only one copy kept.
6. **The test set is frozen** with a checksum (`data/splits/test_FROZEN.sha256`) and used **only once**, at the very end.

### 5.4 Remaining Phase 2 steps

1. Finish the downloads.
2. Build a manifest for each dataset (one line per clip: duration, sample rate, loudness, clipping, audio hash, transcript, source).
3. Build the splits and run the leakage checks.
4. Write **`docs/data_audit.md`**: hours, clips and speakers per language and split, quality problems, character inventory, leakage results.
5. **Stop for your approval** before Phase 3.

---

## 6. What comes next (Phases 3–9)

| Phase | What will be done | Output |
|---|---|---|
| **3. Baseline pipeline** | Audio features (log-Mel), text tokenizer, first small model (**DS-CNN + GRU + CTC**), unit tests, prove it can memorize a tiny batch | Working training pipeline |
| **4. Baseline training** | Train Tiny / Small / Base model sizes on the pilot data and measure accuracy per language | First real WER/CER numbers |
| **5. Teacher (optional)** | Use 60db Garuda for extra labels, **only with written permission** | Labeled-data comparison |
| **6. Accuracy improvement** | Error analysis; better tokenizer, augmentation, bigger model; try a **causal Conformer** if needed | Best model for the pilot |
| **7. Streaming** | Real-time chunked processing (160 / 320 / 640 ms), latency measurement | Live partial transcripts |
| **8. Mobile and deployment** | Export to ONNX / Core ML, INT8 quantization, tests on real phones and laptops | Deployable model |
| **9. Final report** | One run on the frozen test set; per-language accuracy, size, speed | Final handover |

### Model plan in one line

`Microphone → 16 kHz audio → log-Mel features → causal CNN (DS-CNN) → one-direction GRU → CTC text output`. Several sizes are trained and compared. **The smallest model that meets every language's accuracy target wins.** If none does, a compact causal Conformer is tried.

### Plan for 22 languages (after the pilot)

- **Stage A (now):** Hindi, English, Hinglish pilot: prove the pipeline and choose the model family.
- **Stage B:** the 12 major Indic languages with good public data (the same ones the 60db teacher covers).
- **Stage C:** the 10 low-resource languages (Bodo, Dogri, Kashmiri, Santali, Sindhi, Manipuri, Sanskrit, and others).
- The text system is built **multi-script from day one**: Devanagari, Bengali, Tamil, Urdu (right-to-left), Ol Chiki and others.
- Shrutilipi already has 17 Indian languages, so it will be reused in Stage B.

---

## 7. Risks to be aware of

| Risk | Impact | Mitigation |
|---|---|---|
| Slow internet | Downloads take hours to a day | Smaller pilot; resumable downloads. |
| 22 languages vs 10–15 MB size target | A tiny model probably can't do 22 languages well | Measure first; options are language packs, one model per language family, or a larger model. |
| Laptop GPU (4 GB) | Too small to train 22 languages on thousands of hours | Pilot locally; **cloud GPU needed** for Stage B/C. |
| Noisy labels (Shrutilipi, People's Speech) | Lower accuracy ceiling | Filtering, error analysis, report per language. |
| Domain mismatch (news, lectures, US recordings) | Weaker on everyday conversation and Indian-accented English | Add conversational data in later stages. |
| No speaker IDs for Hindi/English | Test scores may be slightly optimistic | Split by file or recording; documented. |

---

## 8. Decisions needed from you

1. **Language list:** confirm the 22 languages, plus English and code-switching. Which script for Manipuri (Bengali or Meetei Mayek) and Sindhi (Arabic or Devanagari)?
2. **Language at runtime:** will the user or app choose the language, or must the model detect it automatically?
3. **Size vs accuracy:** if 10–15 MB isn't possible for 22 languages, which is acceptable: language packs, family models, or a larger single model?
4. **Cloud GPU budget** for the 22-language stages.
5. **Accuracy targets:** the minimum acceptable WER/CER for each language.
6. **60db.ai permission:** written confirmation that Garuda outputs may be stored and used for training (needed only for Phase 5).

---

## 9. File map

| File | Purpose |
|---|---|
| `CLAUDE_CODE_STT_BUILD_SPEC.md` | The project rulebook (spec) |
| `docs/PROJECT_STATUS.md` | **This document:** overall progress |
| `docs/phase1_audit.md` | Detailed Phase 1 audit |
| `docs/data_audit.md` | *(coming at the end of Phase 2)* detailed data report |
| `configs/data.yaml` | Dataset choices, versions, pilot sizes |
| `scripts/phase1_*.py` | Phase 1 API and dataset probes |
| `scripts/phase2_download.py` | Downloads pinned dataset files |
| `scripts/phase2_build_manifest.py` | Measures every clip and writes manifests |
| `scripts/phase2_make_splits.py` | Builds leakage-safe train/validation/test splits |
| `src/text/normalize.py` | Text cleanup for duplicate detection |
| `tests/test_normalize.py` | Unit tests (6 passing) |
| `experiments/` | Probe outputs and download logs |
| `D:\STT-60db-data\raw\` | Downloaded raw data (never modified) |
