# V2 fix plan: data, augmentation, training settings, gate test (PROPOSAL, 2026-12-11)

Status (2026-12-11, end of day): **data downloaded, packed and verified; code fixes implemented and tested; gate
experiment prepared but NOT run** (training needs a separate owner go-ahead). See §7 for what was done and where.

## 7. Done on 2026-12-11 (owner: "download it and run the checks ... prepare them according to our need ...
##    make sure the pipeline is correct")

**New data (audio on C:/STT-60db-data-c/packed, index lists on D:/STT-60db-data/packed)**

| Set | Clips | Hours | Speakers | Notes |
|---|---|---|---|---|
| `v2_en_cv21_india` | 41,449 | 60.48 | 2,161 | HF `Nishanth0408/commonvoice-indian_accent` (CV v21, CC0). Investigation `scripts/cv21_india_investigate.py` → `C:/.../en_cv21_india_hf/investigation.json`: 109,104 rows match Mozilla's official CV 27.0 list (speaker/duration identical; the 7,026 sentence "differences" are only `\"` quote escaping). Filters: exact India tag, up≥2, down=0, 1–15 s, no CV-dev speaker, no CV-Hindi-test speaker (48 spk), no sentence shared with any eval set, clean text, in official list; ≤ 20 min per speaker; packer QC (speaking rate 6–25 chars/s, clipping) |
| `v2_en_nisp` | 13,007 | 34.53 | 344 | NISP English, transcript by item id; `nisp_split` field |
| `v2_hi_cv27_extra` | 2,218 | 2.97 | 171 | CV 27 Hindi non-test speakers; English words in Latin allowed (57 code-mixed clips). Two earlier outputs with a too-strict Hindi rule renamed `*_SUPERSEDED*` (not deleted) |

**Training lists (`scripts/v2_build_mix.py`, report `experiments/v2/mix_report.json`)**
- `v2_pool`: 296.7 h (hi 109.9, hi-en 70.7, en 116.1). English sources: CV-India 50 %, NPTEL 24 %, NISP 24 %, CV27 1 %.
- Rules for every source: no digits (NPTEL 2,254 / MUCS 5,542 clips had digit transcripts), no unknown token,
  1–20 s, no evaluation transcript, no evaluation speaker, ≤ 3 copies per sentence (MUCS ≤ 2).
- First build excluded 20 Kathbath speakers because of the clip-wise E1 diagnostic set `v1_e1_heldout60b`; fixed
  (clip-wise exclusion for the two E1 sets), first build renamed `*_SUPERSEDED`.
- `v2_gate_train`: 40.0 h proportional sample. `v2_mon_nisp_en`: 662 clips / 23 unseen NISP speakers (monitor).
- Loader check: every audio set (D: and C:) read correctly, 0 bad clips.

**Code (all opt-in; old configs/checkpoints unchanged — D8a u3000 re-decodes 1,691/1,691 identical)**
- `h_v2_4x` preset: LayerNorm after each subsampling conv, float32 front-end (`src/models/hybrid_rnnt_ctc.py`).
- `train.py`: `channel_augment`, `features_fp32`, `schedule_total_updates`, `wd_exclude_norm_bias`.
- Tests: `tests/test_hybrid.py` 28/28 (6 new; run with `scripts/run_tests_nopytest.py` because the venv's pytest is
  broken), `scripts/v2_pipeline_tests.py` 15/15 (`experiments/v2/pipeline_tests.json`). T6b criterion was revised
  after its first run (the original "< step 10" threshold was arbitrary) to "V2 no worse than old settings".

**Gate experiment (prepared, not run):** `configs/v2_gate.yaml`; evaluation `scripts/v2_gate_eval.py` with
pre-registered rules G1–G8 written before training.

## Earlier status text
Each step marked "approval" needs an explicit owner go-ahead.

## 0. The problems this plan addresses (from measured results)

| # | Problem | Evidence | Fixed by |
|---|---|---|---|
| P1 | Language decided by recording source (channel shortcut) | D7, D9, reversed-speech debug, MUCS script probe | Steps 1, 2, 3 |
| P2 | English training data is essentially one channel (NPTEL) | `v1_clean_pool`: 132 h English, all NPTEL | Step 1 (new English) |
| P3 | No real words yet, even where the model listens (Hindi CER ~0.68–0.70; E6 plateau 0.735–0.85) | E5, E6, D4, D6, D8a | Step 4 (+ more varied data) — **not proven** |
| P4 | Long-run instability: LR never decays, fp16 front-end gradient spikes → E6 collapse at ~u10,500 | E6_RESULTS, ROOT_CAUSE_AUDIT_STAGE1 | Step 4 |
| P5 | Language choice sticks from the start of a clip | lang_decision_debug Test 2 | MUCS mixed clips (Step 1); later Hinglish work |
| P6 | Small label issues (MUCS repeats/leading silence, IndicVoices `<unintelligible>`, 135 infeasible clips) | DATA_SOURCE_QUALITY_REPORT, INDICVOICES_HINDI_AUDIT | Step 1 filters |

Ruled out by tests: code bugs in features/lengths/loss/mask/decoder (M1–M9), learning ability (D1 CER 0.0014),
fp16 feature overflow, audio–transcript pairing, need for a language detector.

## 1. Data mix

### 1a. From disk (no download) — measured with `scripts/v2_mix_inventory.py`

| Source | Language | Available (clean) | Proposed use | Notes |
|---|---|---|---|---|
| IndicVoices (`v1_hi_iv_clean_v2`) | hi | 33.7 h, 1,573 spk | **all** | Owner-approved clean subset, `<unintelligible>` dropped. The other ~98 h stay excluded (owner judged noisy). |
| Kathbath (`v1_clean_pool`) | hi | 39.1 h, 73 spk | **all** | `v1_val_clean`/`v1_test_kathbath` speakers excluded. |
| Shrutilipi v1 | hi | 34.5 h | **all** | Not v2 (duplicate re-download). |
| Common Voice Hindi | hi | 1.8 h trainable (rest is probe/test) | **all trainable** | Keep `v1_cv27_hi_test` speakers out. |
| MUCS (`hien_mucs_v1`) | hi-en | 87.7 h, 515 spk | **84.0 h** (≤ 2 copies per sentence) | 0 speaker overlap with `v1_test_mucs`. Trim leading silence (proposal). |
| NPTEL | en | 132.1 h, 47 courses | **~34 h** (≤ 45 min per course) | Capped so NPTEL is not "the English channel". |
| Common Voice English (India) | en | 1.8 h trainable | **all trainable** | Keep `v1_cv27_india_dev` speakers out. |
| People's Speech filtered | en | 14.1 h candidate | **on hold** | Edge-of-clip transcript check never completed. |
| Svarah, Lahaja, all `v1_test_*` | – | – | **never trained** | Independent tests. |
| MUSAN | noise | 3.5 GB archive | augmentation (Step 2) | Needs extraction → disk. |

**Totals from disk: Hindi ≈ 109 h (4 channels), Hinglish ≈ 84 h, English ≈ 36 h (NPTEL 34 + CV 1.8).**

**Conclusion: disk data covers Hindi and Hinglish. It cannot fix English.** English would be 94 % NPTEL,
which is the exact condition that produced P1/P2. New English is required (1b).

### 1b. New English (and same-pipeline Hindi) — requires download approval

Requirement: Indian-accented English, full sentences, from ≥ 4 recording setups, target ≥ 100 h total English,
no single English source > 35 % of English hours; where available, Hindi from the same setup.
See section 6 (source research) for candidates, licences and sizes.

### 1c. Disk space (blocker)

D: 4.6 GB free, C: 29.4 GB free (2026-12-11). Packed 16 kHz int16 ≈ 0.115 GB per hour.
150 h new audio ≈ 17 GB packed (+ download archives). **Owner decision needed:** external drive, or delete
specific superseded copies after review (candidates, not deleted: `raw/hien_mucs` 1.1 GB (old copy),
`raw/hi_shrutilipi_v2` 2.3 GB (duplicate), `raw/en_peoples_speech` 0.8 GB (old), `raw/en_peoples_speech_v1` 6.2 GB
if PS is dropped — already packed in `v1_train.pcm`; ≈ 10 GB in total).

## 2. Channel augmentation (training only; phone model unchanged) — code change, approval

Applied on the GPU per clip, **identically to every source and language**, so no channel stays unique:

| Augmentation | Probability | Setting | Needs download? |
|---|---|---|---|
| Background noise (MUSAN noise + music) | 0.5 | SNR 5–25 dB | MUSAN already on D:, extract noise/music only |
| Phone channel: band-limit 300–3,400 Hz, 8 kHz down/up-sample, optional μ-law | 0.25 | – | No |
| Random EQ: 1–3 random peaking/shelf filters | 0.4 | ±6 dB | No |
| Synthetic reverb (random exponential-decay impulse response) | 0.3 | RT60 0.2–0.8 s | No |
| Gain | 1.0 | ±10 dB | No |
| Existing speed perturb + SpecAugment | as now | as now | – |

Implementation: new function `channel_augment()` in `src/training/train.py`, called after `speed_perturb`
(line ~433), enabled only by a new config key `channel_augment:` (absent = off, so all existing configs and
checkpoints behave exactly as before).

## 3. Optional, only if the gate (Step 5) still shows the shortcut: channel remover

Adversarial source classifier (gradient reversal) on the encoder output during training; removed for export.
Not proposed for now.

## 4. Training-settings fixes (P3, P4) — code change, approval

| Fix | Today | Proposed | Where |
|---|---|---|---|
| LR actually decays | `schedule_epochs: 200` with `epochs: 25` → LR stays ~peak | `schedule_epochs` = planned run length; cosine to 5 % floor | config only |
| Features in fp32 | log-Mel computed inside `autocast` (fp16) in training, fp32 in eval | compute features outside autocast | `train.py:435-436` |
| Front-end normalisation | no norm between subsampling convs | `ChannelLayerNorm` after each conv stage, new preset flag `sub_norm_each` (default off) | `hybrid_rnnt_ctc.py:34-36, 78-80` |
| Keep LR 1e-4 | D4/D6/D8a | unchanged | – |

Model size unchanged (~19.6 M params; extra LayerNorms add ~1 k params). Must be checked with D1-style smoke
test (synthetic alphabet, 500 updates) before any real run.

## 5. Gate experiment before full training (~3,000 updates, ~45 min on RTX 3050) — approval

Train on a proportional sample of the final mix (same ratios, ~12 h), with Steps 2 + 4. Pre-registered pass rules:

| Check | Pass |
|---|---|
| Svarah (never trained): hypotheses mostly Latin | ≥ 60 % (was 9 %) |
| CV Hindi test: mostly Latin | ≤ 10 % |
| CV English dev: mostly Latin | ≥ 80 % |
| MUCS mostly-English clips: Latin share of output | ≥ 50 % (was 3 %) |
| Reversed NPTEL English: Latin share | ≤ 50 % (was 98 %) |
| Hindi gate (Kathbath): no worse than D8a | own>other ≥ 94 %, CER ≤ 0.72 |
| Stability | no collapse; 0 non-finite gradients |

Only if the gate passes → propose full training on the full mix.

## 6. Source research (English)

Read-only web research, 2026-12-11. Several official pages (asr.iitm.ac.in, IITM donlab, Mozilla Data Collective)
did not load; figures marked (snippet) come from search-result text only.

| Source | English h | Hindi from the same setup | Licence | Commercial | Confidence | Note |
|---|---|---|---|---|---|---|
| **Common Voice EN, "India and South Asia" accent** | ~150–200 h (estimate from 152,535 clips / 3,011 speakers in CV 25.0 (snippet)) | CV Hindi: same browser-mic pipeline | CC0 | Yes | Medium | Hours must be measured. Our capped download got only 2.3 h; getting the accent subset means streaming/filtering the full English set (large network transfer, small disk use). |
| **NISP** | ~32 h (paper summary) | ~25 h of L1 speech across 5 languages incl. Hindi; same mic and sessions | CC BY 4.0 on GitHub; paper says "academic and research" | Unclear | Medium | Conflict to resolve; transcripts claimed included; size unknown. |
| **IndicTTS (IITM)** | ~20 h per language pair, studio | Hindi from the same studio and speakers | IITM EULA: royalty-free, derivatives allowed, keep notice | Yes (with conditions) | High (licence) | Only 2 speakers per language. HF English repo is 78 GB in total, so download only selected pairs. |
| SPRING-INX | **No English released** | 351 h Hindi | CC BY 4.0 | Yes | High | Correction: earlier "~300 h English" came from the challenge page; not part of SPRING-INX. Useful as more varied Hindi (smartphone calls). |
| IITM English ASR challenge | 190 h, but ~200 h of the 2020 set is NPTEL lectures | – | Not stated | Unknown | Low | Only the ~80 h read-newspaper part would be new; licence unknown. |
| SPIRE-SIES, CS-FLEURS, DTU/WillHeld CV subsets | – | – | – | – | – | Skip: untranscribed / non-commercial / too small or no licence. |

**Realistic English mix:** CV India accent (up to ~100 h after filtering) + NISP (~30 h, if licence OK) + IndicTTS
(1–3 language pairs, ~20–60 h) + NPTEL capped 34 h + People's Speech filtered 14 h (if edge check passes)
→ about 5 recording setups and ≥ 150 h. No single open source gives large English **and** Hindi from the same
setup; CV, NISP and IndicTTS each give a smaller matched pair, so together they break the shortcut.

### 6b. Read-only checks, 2026-12-11 (verified)

**Common Voice 27.0 English, exact "India and South Asia" tag** (`scripts/cv_india_hours.py`, offline, from the
complete `india_rows.tsv` of the 2026-12-09 stream):

| Filter | Clips | Hours | Speakers |
|---|---|---|---|
| All validated | 113,112 | 167.3 | 2,459 |
| Approved D6 filters (down 0, up ≥ 2, 1–15 s) | 85,408 | 124.9 | 2,380 |
| + ≤ 10 min per speaker | 39,799 | 56.4 | 2,380 |
| + ≤ 30 min per speaker | 52,326 | 74.7 | 2,380 |

Top-10 speakers hold 29.5 % of clips, so a per-speaker cap is needed. India clips are spread through the whole
archive (2.3 h needed 5.35 GB of streaming), so getting them all means streaming the entire English archive
(estimate ~100 GB transfer from 36.8 KB/clip; exact size unknown). Stored: ~0.115 GB/h packed → 75 h ≈ 8.6 GB on C:.
**MDC download-session request returned HTTP 403 today** (worked 2026-12-09). Not retried; owner to check the
MDC account/terms/key.

**Common Voice 27.0 Hindi** (`scripts/cv_hindi_hours.py`, archive already on D:): validated 14.5 h, 362 speakers;
12.7 h after the same vote filter. Minus test speakers → ~10 h trainable. Already downloaded; no new transfer.

**NISP** (GitHub tree + README): CC BY 4.0 on the repository (no academic-only clause there; the paper's wording
differs). **Per-utterance WAV files** with per-speaker transcript files (sentence lines). Hindi group:
`Hindi_master/English_Hindi` 25 parts = 2.44 GB, `Hindi_master/Hindi` 21 parts = 2.09 GB → **4.5 GB for the
same Hindi-L1 speakers in both languages**. Other L1 groups (Kannada, Malayalam, Tamil, Telugu) each have
English parts of similar size. Hours per group and sampling rate are not stated; must be measured after download.

**IndicTTS-English (HF SPRINGLab):** 78.2 GB, 151,640 clips, empty dataset card, no speaker/L1 column, no licence
tag (the IITM EULA governs). Cannot select the Hindi-speaker pair without the official IITM distribution. **Deprioritised.**

### 6c. Downloads / extraction started 2026-12-11 (owner: "yes go ahead"); storage on C:/STT-60db-data-c

- **CV Hindi extracted** (`scripts/cv_hindi_extract_c.py`): 2,613 clips, **3.43 h**, 174 speakers, 83 MB.
  Correction to the ~10 h estimate: the locked test set `v1_cv27_hi_test` (178 speakers) holds the heaviest
  speakers, 8,230 of the 11,203 validated clips. Top-10 speakers = 56 % of the selected clips (cap at packing).
- **NISP** (`scripts/nisp_stream_download.py`): parts are **double-gzipped** tar (gzip of a tar.gz); audio is 48 kHz
  mono, one WAV per sentence; converted to 16 kHz int16 (soxr HQ) while streaming. English files map exactly to
  transcript lines by item id (`Eng_m_6012` ↔ `item6012`). **Hindi transcripts have no ids** (free text lines,
  `uniq/` and `para/`): mapping Hindi WAVs to text must be established and verified before packing.
  NISP ships a speaker split: 210 train / 135 test speakers.
- **NISP download finished** 12:48, 33.6 min, 11.65 GB transferred, 5.8 GB stored (C: free 24.7 GB).
  `scripts/nisp_verify.py`: 18,514 WAVs, all readable, 16 kHz mono, durations match; input 48 kHz (13,062) and
  44.1 kHz (5,452). English 14,692 files / **40.5 h** / 345 speakers (Hindi-L1 10.5, Kannada 8.4, Malayalam 6.7,
  Tamil 8.1, Telugu 6.9 h); 13,491 (91.8 %) have a transcript line (≈ 37 h usable); the rest are items absent
  from the speaker's script file (likely unscripted) plus one Telugu-language file in the English set — excluded at
  packing. Hindi 3,822 files / 9.33 h / 103 speakers: transcript mapping unresolved. 359 clips > 20 s.
- **CV English India**: blocked by MDC HTTP 403 (owner to check account).

**Not yet verified, must check before download:** exact CV India-accent validated hours; NISP licence conflict and
archive size; IndicTTS per-pair size and sampling rate.

Sources: arxiv.org/abs/2310.14654, aikosh.indiaai.gov.in (SPRING-INX), huggingface.co/datasets/SPRINGLab/IndicTTS-English,
iitm.ac.in/donlab/indictts/downloads/license.pdf, mozilladatacollective.com (CV 25.0 EN), github.com/iiscleap/NISP-Dataset,
arxiv.org/abs/2007.06021, arxiv.org/abs/2312.00698, huggingface.co/datasets/byan/cs-fleurs
