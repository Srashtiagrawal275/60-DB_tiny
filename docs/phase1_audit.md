# Phase 1 — Read-only Discovery & Audit Report

Date: 2026-11-30
Scope: Phase 1 from `CLAUDE_CODE_STT_BUILD_SPEC.md`. No training was run, nothing was downloaded or installed, and no source data was modified.

Files created in this phase:
- `docs/phase1_audit.md` (this report)
- `.gitignore`
- `scripts/phase1_teacher_probe.py` (REST probe with a 5-minute audio budget guard)
- `scripts/phase1_ws_probe.ps1` (WebSocket probe)
- `experiments/phase1_api_check/`: raw API responses, the budget ledger, and the 16 kHz test input

The `.env` file holding `SIXTYDB_API_KEY` was created by the project owner. The key is never printed or logged.

Status legend: **VERIFIED** (checked directly), **DOCUMENTED** (stated in public 60db.ai docs but not tested with a key), **UNVERIFIED** (not checked or unknown).

---

## 1. Project repository

| Item | Finding | Status |
|---|---|---|
| Project folder `STT-60db-tiny/` | Contains only `CLAUDE_CODE_STT_BUILD_SPEC.md`. No code, data, configs, or `.env`. | VERIFIED |
| Git | Not a git repository. | VERIFIED |
| 60db.ai credentials | No 60db-related environment variables found. No `.env` file. | VERIFIED |
| Dataset in project | **None.** | VERIFIED |

### Related items outside the project (inspected read-only, with your permission)

**`Downloads/omni-voice-api/` — a 60db TTS / voice-cloning project, not an STT dataset** (VERIFIED)
- It uses the pretrained `k2-fsa/OmniVoice` TTS model (about 3.1 GB cached) plus emotion and accent LoRA adapters. Its `on-prem.md` describes it as the "60db TTS" stack.
- It has two emotion datasets with transcripts. **Neither is a 60db.ai STT dataset:**
  - `data/emotions/local_run_002`: imported from `Downloads/emotions/`. 2,843 English clips (2,818 kept), about 3.6 h, at 24 kHz. Eight acted emotion styles. **No speaker IDs.** Its source and license are not recorded.
  - `data/emotions/datasets/emotion_whisper_lora_…4e5f6e86a9fb`: 2,782 clips taken from the third-party Hugging Face dataset `humair025/emotions-test`. Its license was not checked.
  - Under spec §3.3 these are TTS/emotion assets. They are **excluded** from STT training unless you decide otherwise. They are English only, have unknown speakers, and contain acted speech.
- `training/audit_stt.py` checks TTS manifests by sending clips to a 60db STT endpoint and computing WER against the manifest text.
- `server/professional.py:21` sets `STT_URL = https://stt.60db.ai/v1/transcribe` (can be overridden with `OMNIVOICE_STT_URL`). It is called **with no auth header**, using fields such as `script_correction`, `enable_vad`, `preserve_native_digits`. See §3.2a.
- `.env` contains only `TTS_UI_USERNAME` and `TTS_UI_PASSWORD` (values not read). **No 60db API key was found.**

**60db Flow desktop app** (VERIFIED)
- Installed at `AppData/Local/60db-flow/flow.exe`, version 1.1.0. It is an end-user application and contains no dataset.

**Loose files in `Downloads/`** (VERIFIED by ffprobe; no transcripts)
- `speech-*.wav`: 2 files, 24 kHz mono 16-bit PCM, 67.6 s and 7.6 s. They look like TTS outputs.
- `*_speech_*.mp4`: 5 files, AAC 44.1 kHz stereo, 5–13 s each. Two of them are duplicates.
- Total is under 2 minutes. They are **excluded** from STT data (spec §3.3).

---

## 2. Development environment

| Item | Value | Status |
|---|---|---|
| Environment | Local laptop only (ASUS TUF Gaming A15 FA506IC). No cloud environment found. | VERIFIED |
| OS | Windows 11 Pro 10.0.26200, 64-bit | VERIFIED |
| CPU | AMD Ryzen 7 4800H, 8 cores / 16 threads | VERIFIED |
| RAM | 15.4 GB total, about 5.7 GB free at audit time | VERIFIED |
| GPU (discrete) | NVIDIA GeForce RTX 3050 Laptop, **4 GB VRAM**, compute capability 8.6 | VERIFIED |
| NVIDIA driver / CUDA | Driver 566.07, supports up to CUDA 12.7. `nvcc` is not installed, which is fine because PyTorch wheels bundle their own CUDA runtime. | VERIFIED |
| GPU (integrated) | AMD Radeon Graphics. Not useful for training. | VERIFIED |
| Disk | C: 72.4 GB free. D: 140.9 GB free. | VERIFIED |
| Python | 3.8.0 is the default `python` (end-of-life). Also installed: 3.10, 3.11, 3.14 (via `py`). | VERIFIED |
| Python 3.10 packages | torch 2.0.1+cu118 and torchaudio 2.0.2+cu118. **`torch.cuda.is_available() = True` on the RTX 3050.** numpy 2.2.6 is **incompatible** with this torch build (it raises a NumPy 1.x ABI warning and "Failed to initialize NumPy"). soundfile, librosa, onnx, onnxruntime, jiwer, and sentencepiece are missing. | VERIFIED |
| Python 3.11 packages | numpy 2.4.6 and requests only. No torch. | VERIFIED |
| Python 3.8 / 3.14 packages | None of the checked packages are installed. | VERIFIED |
| Audio tools | ffmpeg (in Downloads), SoX 14.4.2 | VERIFIED |
| Other | Git, Docker Desktop, WSL available | VERIFIED |

### What the hardware means for this project

- A 3–10M-parameter DS-CNN + GRU + CTC model fits comfortably in 4 GB of VRAM. The GPU should be enough for every planned experiment, with batch size limited by sequence length. Mixed precision (FP16/BF16) is supported on compute 8.6, but it must still be checked for numerical stability.
- About 30 h of 16 kHz mono 16-bit WAV is roughly 3.5 GB (about 5.2 GB at 24 kHz). Processed data and features should go on **D:**, which has the most free space.
- With only about 5.7 GB of RAM free, data should be streamed from disk with small DataLoader worker counts rather than held in memory.
- Proposed environment: a new **Python 3.11** virtual environment inside the project, with a current CUDA 12.x PyTorch wheel. The existing Python 3.10 install will not be touched. Its torch 2.0.1 build is old and conflicts with its numpy 2.x. Python 3.8 is too old for current PyTorch, and 3.14 may lack wheels for some packages. Nothing will be installed until you approve.
- This laptop can stand in for a laptop deployment target. Android and iOS devices still need to be supplied for Phase 8.

---

## 3. 60db.ai resources (from public documentation)

Nothing below was tested with an API key; all of it comes from public pages.

### 3.1 Products

The public site lists: 60dB Kaak (TTS), **60dB Garuda (multilingual STT)**, Vyas (LLM), Smriti (memory), Judge, Token Factory, Realtime, Music, Flow, Voice Cloning, Voice Library, Telephony, and an MCP Server.
**Garuda is the only STT/ASR product.** The other products must not be used as ASR teachers or evaluators (spec §8.1).

### 3.2 Candidate STT teacher: 60dB Garuda / `60db-stt-v01`

| Property | Finding | Status |
|---|---|---|
| Model ID | `60db-stt-v01`, shown in WebSocket session messages. The REST API has **no model parameter**, so the model version cannot be pinned. | DOCUMENTED |
| REST endpoint | `POST https://api.60db.ai/stt` (multipart). Auth: `Authorization: Bearer <key>` | DOCUMENTED |
| REST input | WAV, MP3, M4A, OGG, FLAC, WebM, MP4 audio. Max **10 MB** and **1 hour** per file. | DOCUMENTED |
| REST output | `text`, `language`, `segments[]` (with per-segment `confidence`), and optionally `words[]` with `start`/`end` and per-word `confidence`. Also `snr_db`, `rtf`, and `warnings`. | DOCUMENTED |
| Options that rewrite text | `context` (LLM refinement), `keywords`, `script_correction`. Teacher runs must **disable** these and record the settings used. | DOCUMENTED |
| Streaming | WebSocket `wss://api.60db.ai/ws/stt`. Accepts linear16 audio at 16/24/44.1/48 kHz and **resamples to 16 kHz internally**. Returns interim and final results, plus per-word `probability` on finals. | DOCUMENTED |
| Logits / soft targets | **Not exposed.** Only text, timestamps, and confidences are returned, so distillation would be filtered **pseudo-label** training, **not logit distillation** (spec §8.3). | DOCUMENTED |
| Languages | The docs disagree: they give 39, 40, and 45 languages in different places. 12 Indian languages are listed: as, bn, gu, hi, kn, ml, mr, ne, or, pa, ta, te. The definitive list must come from `GET /stt/languages` once a key is available. | DOCUMENTED, inconsistent |
| Pricing | WebSocket: $0.00000833 per second (about **$0.03 per audio hour**, or about $0.90 for 30 h), with a $0.01 minimum per session. REST is billed in plan credits at an STT rate the docs do not state. Diarization adds 30%. | DOCUMENTED |
| Concurrency | Free 2, Starter 10, Creator 20, Pro unlimited. Exceeding the limit returns HTTP 429. | DOCUMENTED |
| Retention | The only stated retention is a 30-day re-upload cache (on by default; can be turned off with `cache=false`). No general retention policy is documented. | DOCUMENTED / incomplete |

### 3.2a Second STT endpoint: `stt.60db.ai` (not in public docs)

| Check | Result | Status |
|---|---|---|
| Where it appears | `omni-voice-api/server/professional.py`, as `POST https://stt.60db.ai/v1/transcribe` | VERIFIED |
| Auth in code | None. No API key or token is sent. | VERIFIED |
| DNS | Resolves to 206.1.59.71 | VERIFIED |
| Reachability from this laptop | HTTPS requests **time out**. This could mean it is IP-restricted, internal or VPN-only, or down. No audio was sent. | VERIFIED |
| Public API comparison | `GET https://api.60db.ai/stt/languages` returns `401 "Access token required"`, so the documented API needs a key. | VERIFIED |

Spec rule 7 forbids relying on undocumented endpoints. `stt.60db.ai` will **not** be used as a teacher until you confirm that it is an authorized endpoint and tell me:
- which model it serves,
- how to reach it (for example VPN or IP allow-list), and
- whether its outputs may be stored and used for training.

### 3.2b Live API verification with the project API key (VERIFIED)

**Budget:** the project owner capped API audio at 5 minutes (300 s). The cumulative ledger in `experiments/phase1_api_check/budget_ledger.json` shows **90.5 s used**. That total includes 75.3 s of requests that were rejected before any audio was processed, counted conservatively. Only **15.2 s** of audio was actually transcribed.

**Test audio:** `Downloads/speech-1791797374495.wav`, 7.6 s. This is a non-client TTS output. No client audio was sent.

**Settings:** `cache=false`, no `context` (so no LLM refinement), `script_correction=false`.

| Check | Result |
|---|---|
| `GET /stt/models` | HTTP 200. One model: **`60db-stt-v01`** ("60db STT v01"). It reports `languages: 39` and the features auto-LID, diarization, word_timestamps, code_switching_indic_english, continuous_mode, telephony_mulaw, and websocket_streaming. |
| `GET /stt/languages` | HTTP 200. `total: 46`, which is **45 languages plus `auto`**. That **contradicts the model's own count of 39.** The 12 Indic languages are as, bn, gu, hi, kn, ml, mr, ne, or, pa, ta, te, each code-switchable with English. Output uses native script only (`romanized_output_supported: false`). |
| Vendor `wer_target` per language | These are **60db's own targets, not measured results**: hi 0.28, bn 0.25, mr 0.24, pa 0.23, gu 0.28, as 0.30, ne 0.31, or 0.35, te 0.40, kn 0.45, ta 0.49, ml 0.53, en 0.08. They suggest the teacher is weaker on the Dravidian languages, which affects pseudo-label quality. |
| First REST attempt | HTTP 400 `Invalid file type`. My script sent the file without a MIME type. Fixed by sending `audio/wav`. |
| `POST /stt` (REST) | HTTP 200. Language detected as `hi`; acoustic LID confidence 0.975, with per-language scores returned. RTF 0.14. Fields: `text`, `segments[]` (segment-level `confidence`), `words[]`, `language_detection`, `warnings`, `text_llm_corrected` (null), `cached` (false). |
| REST word timestamps | **Not real alignments.** All 16 words are exactly 7.62 s ÷ 16 = 0.476 s long, so the timings are spread evenly. They cannot be used for forced alignment or segment trimming. |
| REST per-word confidence | **Not returned**, even with `include_confidence=true`. Only segment-level confidence is available. |
| WebSocket `wss://api.60db.ai/ws/stt` | Works with linear16 at 16 kHz. The session reported model `60db-stt-v01`, and no config keys were ignored. |
| WebSocket latency (one 7.6 s clip, laptop network) | `speech_started` at 194 ms. First partial at **1.26 s** after audio start. Partials every 300–500 ms. Finals arrived 0.5–0.8 s after the last partial of each sentence. No `turn_complete` arrived within 8 s of `finalize`. This is a single sample, not a benchmark. |
| WebSocket word `probability` | Same as the segment confidence, repeated for every word. Word times are again spread evenly. **Not per-word scores.** |
| Interim language label | Flips between `mr`, `lv` and `hi` on partial results; finals settle on `hi`. Language labels from partials are not reliable. |
| REST vs. streaming transcript | They differ slightly on the same clip. For example, REST gave "शब्दों सेहा ते" and streaming gave "शब्दों से हाथे". The REST batch output should be the pseudo-label source. |
| Rate-limit headers | None returned on REST responses. |

**What this means for teacher use (spec §8):**
- **Logit / soft-target distillation is not possible.** Only text, segment confidence, and LID scores are exposed.
- At most, the teacher can provide **text pseudo-labels with segment-level confidence filtering**.
- Its LID scores could support language-label verification.
- Accuracy of the transcript on this clip **cannot be judged**, because no human reference exists.

### 3.3 Terms of service

From https://60db.ai/terms-and-conditions, which incorporates Common Paper CSA Standard Terms v1.1 (not reviewed):

- **Using outputs to train another model (distillation): not addressed.** It is neither permitted nor forbidden in the visible text.
- **Benchmarking or evaluating against 60db models: not addressed.**
- **Ownership of outputs: not addressed.**
- 60db **may use Customer Content and Usage Data, in aggregated form, to train its own models.** This matters if the client's private audio is sent to the API.
- Data residency and commercial-use specifics are not addressed.

→ **Written confirmation from 60db.ai is needed** before teacher outputs are stored or used for training (spec §2.3, §8.1, §8.3).

### 3.4 Dataset

- **No 60db.ai dataset was found**: none locally, none in the docs, and none on the public site. The only related page is "Voice Data Partnerships" (https://60db.ai/voice-data-partnerships), which is a licensing contact page with no catalog.
- The expected ~30 h dataset is **entirely unverified**: its access method, license, transcript coverage, languages, speakers, and formats are all unknown.
- Under spec §3.3, this blocked Phase 2. **Superseded 2026-12-01:** the project owner chose public datasets instead (§3.5).

---

### 3.5 Public datasets chosen by the project owner (added 2026-12-01)

**Decision (project owner, 2026-12-01):** no 60db.ai STT dataset exists (§3.4). The project owner directed that public Hugging Face datasets be used instead. The first target scope is **Hindi (hi)**, **English (en)**, and **Hindi–English code-switched speech (hi-en)**. Six candidates were supplied, two per language; one per language was selected.

Method: Hugging Face Hub API, the dataset-viewer API (`datasets-server.huggingface.co`) for sizes, splits, column statistics and text samples, and ffprobe on **2 clips per selected dataset** (a few hundred KB, kept outside the project in a temp folder). No bulk audio was downloaded. Raw probe outputs are in `experiments/phase1_dataset_audit/`, produced by `scripts/phase1_dataset_probe.py` and `scripts/phase1_leakage_probe.py`.

Hours marked "est." are rows × mean clip duration from the viewer statistics. For large splits those statistics come from the first ~5 GB only (`partial: true`), so the estimates are approximate.

#### Selected

| Lang | Dataset | License | Train | Held-out splits | Audio (verified on 2 clips) | Speaker IDs |
|---|---|---|---|---|---|---|
| en | `MLCommons/peoples_speech`, config **`clean`** | CC-BY 2.0–4.0 mix (card). The `clean_sa` / `dirty_sa` configs are CC-BY-SA and are **not** used. | 1,501,271 clips, ≈5,790 h est., 392 GB | validation 18,622 (≈33 h est.); test 34,898 (≈60 h est.) | FLAC, 16 kHz, mono, 16-bit. Train clips ≤15 s (median 14.8 s). | **None.** Clip IDs carry the source-recording name. |
| hi | `Paytmlabs/S2R_Shrutilipi_hindi`, config `hindi` (mirror of `ai4bharat/Shrutilipi`) | Mirror: **unknown**. Original `ai4bharat/Shrutilipi`: CC-BY-4.0, **gated** (auto-approve form, needs a HF login). | 721,451 clips, ≈1,348 h est., 93.2 GB | validation 13,224 (≈25 h est.). **No test split.** | FLAC, 16 kHz, mono, 16-bit. Median 6.2 s. | **None.** |
| hi-en | `dianavdavidson/MUCS-Hinglish` (MUCS 2021 subtask 2, OpenSLR 104) | CC-BY-4.0 | 52,825 clips, 89.86 h (card; ≈96.6 h est.), 9.4 GB | official test 3,136 (5.18 h card) | WAV PCM, 16 kHz, mono, 16-bit. Median 5.6 s. | **Yes.** 251 train speakers, 30 test speakers. |

#### Not selected

| Lang | Dataset | Reason |
|---|---|---|
| en | `ylacombe/english_dialects` (OpenSLR 83) | About 31 h of read speech from 120 speakers, British-Isles accents only, with the same prompt sentences repeated across speakers. 48 kHz audio. CC-BY-SA-4.0. Too narrow for general English and no Indian accents. Could be added later as a small accent-robustness set. |
| hi | `ketav/parakeet-hindi-asr` | The Hindi half (530 h) is listed only as "various Hindi speech datasets", and files are renamed `hindi_NNNNNN.wav`, so **provenance and per-source licenses cannot be verified**. The dataset-level Apache-2.0 label cannot override upstream licenses. The English half is LibriSpeech. In the viewer the manifest text shows as **mojibake** (UTF-8 decoded as Latin-1). It is built for fine-tuning pretrained Parakeet, which spec §2.1 forbids. |
| hi-en | `agarwalayushi/hinglish` | Has 815k clips (≈2,264–2,550 h), but **64% are NPTEL Spoken-Tutorial Hindi lectures**: the same source as MUCS. Its first rows are MUCS train utterances joined together, so it **overlaps MUCS**. It also includes **TTS/synthetic voices** (Orpheus, IndicTTS, custom TTS) and several sources licensed only as "See source". It includes a "Hinglish Test TTS" subset of exactly **3,136 clips, the same count as the MUCS test set**. That source (`Shekharmeena/hinglish-test-tts`) is private or gated, so it could not be checked directly; see §3.6. **It must not be mixed with MUCS.** |

#### Transcript conventions (from 100-row samples per split)

| Dataset | Script / casing | Numbers | Issues seen |
|---|---|---|---|
| People's Speech | Latin, lowercase, no punctuation | Train spells numbers out ("nineteen ninety"); **test contains digits** ("1960s") | Labels were produced by aligning existing transcripts, so they are approximate. Normalize numbers before scoring, or WER will be inflated. |
| Shrutilipi | Devanagari, no punctuation | Spelled out ("इकतीस अगस्त") | Mined from All India Radio news by alignment. Visible typos and corrupted conjuncts ("नटवर्क", "द्रदर्शन", "त्र्टिपूर्ण"), so labels are noisy. Formal news domain. Ignore the LLM-generated `continuation` column. |
| MUCS | Devanagari for Hindi + lowercase Latin for English | Digits ("4110", "334") | **The same English word appears in either script** ("लिनक्स" vs "linux", "ऑपरेटिंग सिस्टम" vs "operating system"). That inflates WER/CER for code-switched speech. Domain is technical computer-science lectures. The precomputed `ratio_*` / `count_*` columns contain impossible values (ratio 2.5, negative counts): ignore them and recompute. |

**Shared label rule (proposed):** one text normalizer across all three datasets: Unicode NFC, lowercase Latin, punctuation stripped, and a single number policy. Train one shared tokenizer over Devanagari plus Latin. For hi-en, report results both raw and with a transliteration-tolerant metric.

#### Licensing notes for a commercial client model

- CC-BY: commercial use is allowed **with attribution**. Keep a `docs/data_sources.md` attribution list.
- People's Speech: use `clean` only (CC-BY). Whether CC-BY-SA share-alike carries over to trained model weights is legally unsettled, so the `_sa` configs and `english_dialects` are excluded by default.
- Shrutilipi: train from the **original `ai4bharat/Shrutilipi`** (CC-BY-4.0) once its gate has been accepted. The Paytm mirror's license is "unknown". Use the mirror only if you explicitly accept that risk.
- **Not legal advice.** The client should confirm these terms.

#### Storage and download size (Phase 2 estimate)

Parquet costs about 68 MB per hour of audio for People's Speech and about 69 MB/h for Shrutilipi. A balanced **≈50 h per language** subset is roughly 3.4 GB (en) + 3.5 GB (hi) + 9.4 GB (all of MUCS), plus about 1 GB of eval data: **≈17 GB in total**. That fits on **D:** (140.9 GB free). Full People's Speech `clean` (392 GB) is neither needed nor feasible here.

### 3.6 Leakage and split checks

- **Remote check not completed.** `scripts/phase1_leakage_probe.py` called the dataset-viewer `/filter` and `/search` endpoints. They returned `503 "dataset index is loading"` and then read timeouts (90 s), and the script exited. **No leakage result was obtained remotely.**
- **Moved to Phase 2 and run locally** on the downloaded files. That is more reliable:
  - MUCS: train/test speaker overlap and lecture-ID overlap (`segment_id` = speaker_lecture_part).
  - Exact and normalized transcript duplicates within and across all splits and datasets.
  - People's Speech: source-recording overlap between train, val and test.
- **agarwalayushi ↔ MUCS overlap (VERIFIED from samples):** the first agarwalayushi rows contain MUCS train speaker 100051's opening utterances verbatim, joined together. For example, "दोस्तों bash में nested और multilevel if statement के spoken tutorial में आपका स्वागत है" appears as MUCS segment `100051_GigsEKRBMhvNwolC_0000`. This confirms the two share source material. Whether it also contains the MUCS **test** set is unverified, because `Shekharmeena/hinglish-test-tts` is not accessible. The dataset is excluded either way.
- **Shrutilipi** has no speaker IDs, so speaker-disjoint splits cannot be guaranteed for Hindi. See the Kathbath option in §6.

## 4. Feasibility warning (an estimate, not a measurement)

**Update 2026-12-01:** with the public datasets in §3.5 and the scope narrowed to hi / en / hi-en, data volume is no longer the main limit. About 50 h per language is planned for the first experiments, and more is available for en and hi. The remaining risks are:
- **Domain mismatch.** en is mostly US public-domain recordings. hi is formal All India Radio news. hi-en is computer-science lectures. None of it is conversational or telephone speech, or Indian-accented English.
- **Label noise.** Shrutilipi and People's Speech labels were produced by alignment.
- **Mixed scripts in hi-en.**
- **Weak speaker-disjoint evaluation** for en and hi, which have no speaker IDs.

The original warning below still applies to any language limited to a few hours.

30 hours split across several languages is very little data for training a model from random initialization. For example, 10 languages would average about 3 h each before splitting, and about 2.4 h of training data each after an 80/10/10 split. From-scratch CTC models trained on a few hours per language usually reach only modest accuracy. No accuracy target should be promised until a baseline is measured. If the data really is ~30 h across many languages, you should expect to trade off between:

- narrowing the language scope,
- adding more verified data, or
- relying more on quality-controlled Garuda pseudo-labels from unlabeled 60db audio, if 60db.ai permits it.

---

## 5. Missing information and decisions needed

### Status after the 2026-12-01 dataset decision

1. ~~Dataset location and access method~~ **Resolved:** public Hugging Face datasets (§3.5).
2. **Dataset license.** Partly resolved: the selected sets are CC-BY. Still open:
   - **(a)** the client accepts CC-BY attribution terms for a commercial model;
   - **(b)** you accept the `ai4bharat/Shrutilipi` gate on Hugging Face (needs a HF account and token in `.env` as `HF_TOKEN`), **or** explicitly accept the Paytm mirror's "unknown" license. **Blocks the Hindi download only.**
3. ~~Transcript status~~ **Resolved:** all three have full transcripts. Two were produced by alignment and are noisy (§3.5).
4. ~~Metadata available~~ **Resolved:**
   - Language comes from the source dataset.
   - Speaker IDs exist for MUCS only.
   - en and hi have none, so split en by source recording and hi as described in §3.6.
5. ~~60db.ai API key~~ **Resolved.** The key is in `.env` and was verified with live calls (§3.2b).

The items below **no longer block Phase 2**: the public datasets have human or aligned labels, so teacher labels are optional. They still block any use of Garuda as a teacher (Phase 5).

6. **Written 60db.ai permission** to:
   - store Garuda outputs,
   - use them as pseudo-labels or distillation targets, and
   - benchmark against Garuda.
7. **Client authorization to send private audio to the 60db API**, given that 60db may train its own models on that content.

### Needed before Phase 3 or 4

8. ~~The target language list~~ **Resolved for the first iteration:** hi, en, hi-en. Still open: whether the hi-en output convention should be mixed-script (as in MUCS) or all-Devanagari.
9. **Per-language acceptance thresholds** for WER and CER (spec §11).
10. Hard limits for **package size**, **latency**, and **RAM**, and which of them may be relaxed if they conflict with accuracy.
11. Which **Android and iOS devices** are available for testing.
12. Whether cloud GPUs are allowed, or whether all training must stay on this laptop.

### Clarifications

13. Whether `https://stt.60db.ai/v1/transcribe` is an authorized internal 60db STT endpoint. If it is:
    - which model it serves,
    - how to reach it (it times out from this laptop), and
    - whether its outputs may be used as teacher labels.
14. Whether the English emotion datasets in `omni-voice-api` should play any role. By default they are excluded: they are TTS assets, have no speaker IDs, and have an unverified license.
15. Approval to create a new Python 3.11 virtual environment for this project in Phase 2.

---

## 6. Proposed Phase 2 plan (requires your approval)

Phase 2 can start once you approve this plan and the Python 3.11 venv (item 15). The Hindi download also needs item 2(b).

- Scaffold the project structure from spec §14, with `.gitignore` and `.env.example`. Run `git init` if you want it.
- Create the Python 3.11 venv with `datasets`, `soundfile`, `jiwer`, `sentencepiece`, and a CUDA 12.x PyTorch build.
- Download **subsets only** to `D:` (≈17 GB, §3.5), streaming row by row with a fixed seed. Raw downloads are never modified.
  - **en:** about 50 h from People's Speech `clean`/train, sampled by **source recording** (the clip-ID prefix) so that no recording spans two splits. Use about 3 h of the official validation set as val and about 5 h of the official test set as test.
  - **hi:** about 50 h from Shrutilipi train. Val is about 3 h of the provided validation split. Test is about 5 h from the validation split, kept apart from val. Because there are no speaker IDs, also consider the public, speaker-disjoint **AI4Bharat Kathbath Hindi test** (CC-BY-4.0, gated) as an independent Hindi test. Needs your approval.
  - **hi-en:** all ~90 h of MUCS train, or 50 h if balanced with the others. Val is about 3 h carved **speaker-disjoint** from train. Test is the **official MUCS test** (5.18 h), frozen.
  - **Excluded from all splits:** `agarwalayushi/hinglish` and `ketav/parakeet-hindi-asr`.
- Build manifests and integrity checks: audio stats, transcript coverage, duplicates and near-duplicates, script and character inventory.
- Build leakage-safe splits: speaker-disjoint, with near-duplicates kept in the same split. Then freeze the test split.
- Write `docs/data_audit.md` and `docs/60db_integration.md`.
- Do no teacher API calls on test-set audio, and no training.

## Sources

- https://60db.ai/
- https://docs.60db.ai/api-reference/introduction
- https://docs.60db.ai/llms.txt
- https://docs.60db.ai/api-reference/stt/speech-to-text.md
- https://docs.60db.ai/websocket-api/stt.md
- https://60db.ai/terms-and-conditions
- https://huggingface.co/datasets/MLCommons/peoples_speech
- https://huggingface.co/datasets/ylacombe/english_dialects (OpenSLR 83)
- https://huggingface.co/datasets/Paytmlabs/S2R_Shrutilipi_hindi and https://huggingface.co/datasets/ai4bharat/Shrutilipi (gated)
- https://huggingface.co/datasets/ketav/parakeet-hindi-asr
- https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish (OpenSLR 104, MUCS 2021)
- https://huggingface.co/datasets/agarwalayushi/hinglish
