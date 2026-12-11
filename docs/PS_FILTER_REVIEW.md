# People's Speech quality filter: candidate second English source for D6 (2026-12-09)

Owner-approved scope: quality filtering and a 20-sample export only. **No training, and no packed dataset created.**

- **Script:** `scripts/ps_quality_filter.py`.
- **Outputs:**
  - `data/ps_quality.jsonl`: scores and fail reasons for every clip.
  - `data/ps_candidate_2026-12-09.jsonl`: the selected ids. A candidate list only, not a dataset.
  - `exports/ps_filtered_samples/`: 20 WAV files, `index.tsv` (with empty `ok(y/n)` and `notes` columns for your review) and `summary.json`.

## Input

- The 26,131 People's Speech clips already in packed `v1_train`: 102.75 h, 220 series (shows).
- Audio was read only from `v1_train.pcm`; nothing was modified.
- **Leakage check:** 0 of these series appear in v1_val, v1_test_pilot, pilot_v2_val or v1_e1_heldout60.

## Rule

The rule was fixed before looking at the results, with ranges matched to NPTEL's measured values:

| Criterion | Threshold |
|---|---|
| Duration | 1–20 s |
| SNR | ≥ 35 dB (NPTEL median 35.6) |
| Characters per second of speech | 10–24 (NPTEL p10–p90: 12.5–21.2) |
| Speech-active share | ≥ 0.5 |
| Digital silence | ≤ 10 % |
| Clipped samples | ≤ 0.1 % |
| CTC frames per needed label | ≥ 1.3 |
| Unknown tokens | 0 |
| Bracket tags | none |
| Per-series cap | ≤ 30 min (seeded random), to keep the mix of shows varied |

## Result

| | Clips | Hours | Series |
|---|---|---|---|
| Scored | 26,131 | 102.75 | 220 |
| Pass the rule | 5,343 | 21.47 | – |
| **Kept after the series cap** | **3,519** | **14.11** | **110** |

- **Why clips failed:**
  - SNR: 20,426 (sole reason for 16,056). People's Speech median SNR is 29.9 dB, below NPTEL's 35.6.
  - Speaking rate (cps): 2,671.
  - Speech-active share: 1,960.
  - CTC too tight: 1,750.
  - Clipping: 530.
  - Digital silence: 45.
- **Numbers:** kept transcripts contain no digits; numbers are spelled out, the same style as NPTEL's normalised text.
- **Size:** D6 needs about 1.9 h, so the candidate pool is far larger than needed.

## What the filter cannot check (please listen for these)

1. **Whether the transcript matches the audio, especially at the edges.** People's Speech clips are cut from long recordings, and many start or end mid-sentence (e.g. #5 "that currently moves by truck…"). Speaking rate and CTC feasibility only catch gross mismatches. Please check that the **first and last words** of each transcript are actually spoken.
2. **Accent.** People's Speech is mostly **US** English: public meetings, court hearings, local radio. NPTEL and Svarah are Indian English. D6 asks whether a second recording source removes the NPTEL shortcut, so an accent difference is acceptable there. For production, though, you may want Indian English.
3. Background music, crosstalk, or more than one speaker within a clip.

## Samples (`exports/ps_filtered_samples/`)

20 clips, one per series, spread over the SNR range of the kept clips (35.0–48.7 dB). Mostly about 15 s long; two are 8–9 s. See `index.tsv` for each clip's id, file, series, duration, SNR, speaking rate, frames per label and full transcript.

**Next step, after your review:** if the samples are acceptable, D6 would be designed and submitted for approval. Nothing has been started.
