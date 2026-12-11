# Cleaner English training sources: investigation (2026-12-09)

**Status:** People's Speech is **paused** (owner, 2026-12-09). Its draft files (`data/ps_*`, `data/d6/`, `configs/rc_d6_ps_english.yaml`) are kept but not used, and nothing was published or trained. No download has been made for this investigation; everything below comes from public dataset pages and papers.

## What we need from the second English source

1. **A different recording channel from NPTEL**, ideally *many* devices, so the model cannot detect "English" from the microphone. D7 showed the current model's English is an NPTEL detector.
2. **Clean utterance boundaries.** People's Speech failed here: 18 of 20 samples start mid-speech.
3. **Accurate transcripts** (read or validated speech).
4. **Indian-accented English** preferred, to match the product and the Svarah test set.
5. **A usable licence and a small download.** D: has about 6 GB free, and past downloads were slow.
6. **Never Svarah,** which is the frozen English test set.

## Candidates

| Source | English data | Channel | Boundaries / transcripts | Accent | Licence / access | Fit |
|---|---|---|---|---|---|---|
| **Mozilla Common Voice (English), "India and South Asia" accent** | About 152k clips and 3,011 speakers carry this accent label (CV 25.0 datasheet). One parquet shard (~0.5 GB) should hold roughly 1,500–2,000 such clips (estimate, ≈ 2 h). | **Crowd-sourced, thousands of devices** | **One read sentence per clip** with leading/trailing silence; transcripts are the prompt text, validated by up/down votes | Indian (self-reported label) | **CC0**. Official copy on HF `mozilla-foundation/common_voice_*` is gated (accept terms); new releases on Mozilla Data Collective (needs an account). A third-party parquet mirror exists (`fixie-ai/common_voice_17_0`: en has 90 train shards of ~0.5 GB). | **Best fit** |
| **NISP** (NITK–IISc) | 32.03 h English, 345 Indian speakers, 28,268 utterances (all languages) | **One studio mic for everyone** (CM25 condenser + Focusrite, quiet rooms), 44.1 kHz | Sentence-level read news text, reading checked by a controller, transcripts manually verified | Indian | **Conflicting:** GitHub says CC BY 4.0; the paper says "academic and research purposes only". Needs your decision. | Good quality, but a *single* channel. Bonus: the same speakers and mic also recorded **Hindi**, which allows a direct channel-vs-language control. |
| **LibriSpeech** train-clean-100 | 100 h, read audiobooks | Many home recordings (LibriVox) | Sentence segments, very accurate | US/UK, **not Indian** | CC BY 4.0; 6.3 GB archive (HF parquet shards also available) | Clean but wrong accent; large download |
| SPIRE-SIES (IISc) | 170.8 h spontaneous, **only 23 h transcribed**; 1,607 speakers | Crowd-sourced phones | Spontaneous picture descriptions; long files VAD-split | Indian | Paper page shows CC BY 4.0 (possibly only the paper's licence); access by request form | Possible later; spontaneous, little transcribed |
| Indic TIMIT (IISc) | About 240 h, 80 speakers, TIMIT prompts | Lab recordings | Read, phonetically rich | Indian | Access unclear (records restricted / on request) | Unverified access |
| IndicTTS (IIT Madras) English | Few speakers, studio | One studio | TTS recordings | Indian | Requires the "License for Use of Indic TTS"; site timed out during check | Too few speakers |
| SPRING-INX (IIT Madras) | One source lists about 300 h of English; the paper's release list and the HF repos found show **no English** | Mobile | – | Indian | CC BY 4.0 | English availability **not verified** |
| People's Speech (paused) | 14.1 h passed our filter | Many US sources | **Cut mid-speech** (89 % of selected clips) | US | CC-BY | Paused |

## Recommendation

**Common Voice English, "India and South Asia" accent.** It is the only candidate that meets all requirements at once:
- **Many recording devices.** This is the strongest way to break the channel shortcut. A single-mic corpus such as NISP or IndicTTS could simply become a second channel-detector.
- **Clean single-sentence boundaries** and vote-validated transcripts.
- **Indian accent** and a **CC0** licence.
- About **0.5–1 GB** of download for the ~1.9 h D6 needs.

**Caveats:**
- The accent label is self-reported and not every clip has one.
- Each speaker usually contributes many clips, so the selection must cap clips per speaker.
- Sentences are mostly Wikipedia-style read text, not conversation.
- The official HF copy is gated: the owner's HF account must accept the terms.

**Second choice: NISP**, if the licence suits your use. The same-mic Hindi + English recordings would also be a clean diagnostic of channel vs language.

## Proposed next step (needs approval; nothing downloaded yet)

1. The owner accepts the Common Voice terms on HF (official `mozilla-foundation` copy), or approves the parquet mirror.
2. Download 2 train shards (≈ 1 GB, about 4 % of D:'s free space).
3. Filter:
   - accent = India and South Asia;
   - up_votes ≥ 2 and down_votes = 0;
   - 1–15 s;
   - the same signal and CTC checks as before;
   - at most about 2 minutes per speaker.
4. Export 20 samples with the same review sheet for listening.
5. Only then rebuild the D6 manifest (Common Voice instead of People's Speech) for your inspection. No training before D6 approval.

## Sources

- [Svarah paper](https://arxiv.org/pdf/2305.15760)
- [Common Voice English 25.0 datasheet (Mozilla Data Collective)](https://prod.datacollective.mozillafoundation.org/datasets/cmndapwry02jnmh07dyo46mot)
- [Mozilla Data Collective announcement](https://discourse.mozilla.org/t/exciting-news-mozilla-data-collective/145191)
- [fixie-ai/common_voice_17_0 (HF mirror)](https://huggingface.co/datasets/fixie-ai/common_voice_17_0)
- [WillHeld/accented_common_voice](https://huggingface.co/datasets/WillHeld/accented_common_voice)
- [NISP GitHub](https://github.com/iiscleap/NISP-Dataset)
- [NISP paper](https://arxiv.org/html/2007.06021v1)
- [LibriSpeech, OpenSLR 12](https://www.openslr.org/12)
- [SPIRE-SIES paper](https://arxiv.org/html/2312.00698)
- [Indic TIMIT (IISc ePrints)](https://eprints.iisc.ac.in/65262)
- [IndicTTS database](https://www.iitm.ac.in/donlab/indictts/database)
- [SPRING-INX paper](https://arxiv.org/pdf/2310.14654)
- [SPRINGLab HF datasets](https://huggingface.co/datasets/SPRINGLab/SPRING_INX_Tamil_R1/viewer)

## Step 1: official source verification (2026-12-09, owner-approved plan, steps 1–6)

Checked without logging in and without downloading audio.

| Item | Verified value |
|---|---|
| Official distribution | **Mozilla Data Collective (MDC) only.** The HF `mozilla-foundation/common_voice_17_0` repo now contains only a README: "Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective." |
| Latest release | **Common Voice Scripted Speech 27.0 - English**: MDC id `cmu5jplf300nwmh07iqvk9leo`, folder `cv-corpus-27.0-2026-09-11` |
| Licence | **CC0-1.0** (MDC record). Download requires a free MDC account, agreeing to the dataset terms, and an API key (official SDK: `datacollective`, PyPI v0.8.1) |
| Size | 2,591,456 clips, 3,795.9 h (2,826.8 h validated), 100,546 speakers |
| Indian accent | `indian` = "India and South Asia (India, Pakistan, Sri Lanka)": **153,048 clips (5.9 %), 3,045 speakers** |
| Archive | **One file**, `common-voice-scripted-speech-27-0-englis-e4a13e08.tar.gz`, **94.96 GB**, sha256 `2fbc16e9…a10c7` |
| Disk | D: has **6.1 GB free** |

**Blocker for step 2 ("download only ~2 h"):**
- The official distribution has **no per-accent or per-shard download.** MDC publishes accent subsets only for en-AU, US and UK, not Indian. The whole release is one 95 GB `.tar.gz`, which cannot fit on D:.
- Getting ~2 h from it is only possible by **streaming** the archive and keeping only the Indian-accent clips. Whether that is feasible depends on where `validated.tsv` sits inside the archive:
  - near the start: a few GB of transfer;
  - at the end: the full 95 GB.
- It also depends on whether MDC offers a sample. Both can only be checked with an API key.
- Creating the account and accepting the terms are the owner's actions; I did not do them.

## Step 2: capped streaming selection (2026-12-09), STOPPED AT THE 4 GB CAP

Script: `scripts/cv_mdc_stream_select.py`. Output: `D:/STT-60db-data/raw/en_cv27_india/` (`clips/`, `india_rows.tsv`, `selected.tsv`, `stats.json`, `progress.log`).
- No archive was written to disk.
- People's Speech and Svarah were not touched.
- Attempt 1 failed after 0.26 MB because of a code bug; its log is kept as `..._attempt1_failed`. The cap for attempt 2 was reduced by those 0.26 MB.

| Item | Value |
|---|---|
| Transferred | 3,999,737,856 B (attempt 2) + 262,144 B (attempt 1) = **4.000 GB total** |
| Metadata | validated.tsv: 1,929,854 rows. Exact single-tag "India and South Asia": 113,112. Passing vote and duration filters: **85,408 clips / 124.9 h** |
| Audio members streamed | 105,694 of ~2.59 M (~4 %) |
| **Selected** | **1,018 clips / 1.161 h / 91 speakers**, stored size 33.5 MB |
| Rejections (India rows) | down_votes>0: 27,697. dur>15 s: 7. speaker cap (120 s): 1,180. Not reached before the cap: 83,210 |
| Selection profile | Gender 854 male / 164 female. Age mostly 20s (613), 30s (230), teens (134). Clip length median 3.8 s, mean 4.1 s. Per-speaker time: median 34 s, max 120 s. 0 sentences with digits |

**Why it fell short:** audio is not randomly ordered in the archive. Indian-accent clips came at only ~1 % of members, against 3.3 % overall. The yield was ~0.29 h per GB, so ~2 h would need ~7–8 GB of transfer. Following the owner rule, the filters were not relaxed and the run stopped at the cap.

## Step 3: 20-sample export for listening review (2026-12-09, option 3)

`scripts/cv_review_export.py` decodes the 1,018 selected MP3s (48 kHz) and resamples them to 16 kHz.
- It computes the People's Speech signal, text and CTC scores as **report-only**: no clip is dropped and the filters are unchanged.
- It exports 20 clips, one per speaker, spread over the SNR range.
- Outputs: `exports/cv27_india_samples/` (`cv_NN_snrXX.wav`, `review.tsv`, `review.html`, `summary.json`) and `data/cv27_india_quality.jsonl`.

All 1,018 clips:
- Median SNR 46.9 dB (People's Speech median 29.9, NPTEL 35.6).
- Median 0.47 s of silence before speech and 0.34 s after.
- Energy-based edge check: starts mid-speech 13.7 % (People's Speech samples: 90 %), ends mid-speech 17.3 %.
- Text: 0 % digits, 0.1 % unk.
- 43 % would pass the full People's Speech rule. The flags are mostly active<0.5 (long silences) and SNR<35 (phone noise). Information only.

**Not decided by me:** I can't listen to audio, so the decisions in `review.tsv` are left for the owner.
No new download, no D6 manifest, no training.

## Step 4: owner listening review (2026-12-09), complete
20/20 usable. 0 REJECT.
- 12 ACCEPT.
- 8 CORRECT. Only #4 changes a word ("anyone" → "anybody"). The other 7 corrections are the same words with different punctuation or case.

`review.tsv` is locked read-only. Next decision (owner): keep 1.16 h, or approve a ~8 GB rerun for ~2.3 h. No D6 or training before approval.

## Step 5: fresh 8 GB-capped run (owner-approved 2026-12-09)

Output: `D:/STT-60db-data/raw/en_cv27_india_v2`. The v1 selection is kept as a backup.
- **Stopped at the target**, not the cap: 5,352,783,872 B transferred (cap 8,000,000,000), 6.1 min.
- Filters are identical to v1.
- **1,950 clips / 2.301 h / 192 speakers**; 66 MB stored.
- **Contains all 1,018 v1 clips**, including the 20 owner-reviewed samples.

**Gender:**

| | Speakers | Hours |
|---|---|---|
| Male | 171 | 1.95 |
| Female | 21 | 0.35 (15 %) |

**Age:** 20s 1,265 clips, 30s 390, teens 191, 40s 49, 60s 19, unknown 36.

**Quality** (report-only; `data/cv27_india_v2_quality*.json*`):
- SNR: median 45.4 dB, p10 28.2 dB; 1.9 % of clips below 20 dB.
- Clipping: 0.1 %.
- Edge check: starts mid-speech 14.7 %, ends mid-speech 13.6 %.
- Text: unk 0.1 %, digits 0 %, CTC-tight 0.1 %.
- Clip length: median 3.9 s.

No D6 manifest and no training.
