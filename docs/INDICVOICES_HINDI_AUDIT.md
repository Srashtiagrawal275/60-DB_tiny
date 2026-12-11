# IndicVoices Hindi audit — 2026-12-08

Scope: the 74,454 IndicVoices Hindi clips (131.9 h, 2,041 speakers) packed in `v1_train` (15 + 5 training
files, rev c96f9088). Earlier owner judgement (2026-12-07): "noisy / poor"; the whole source was excluded from
clean training. Today the owner approved a filtered 35 h subset after listening to 40 samples.

## 1. By recording scenario

| Scenario | Clips | Hours | Speakers | SNR p50 | Dur p50 | Clips < 1 s | 1-word clips | `<unintelligible>` | cps outliers | Silence | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Read | 6,145 | 10.5 | 1,635 | 27.8 dB | 4.5 s | 29 % | 40 % | 1.0 % | 6.4 % | 34 % | 854 clips / 2.3 h |
| Extempore | 36,532 | 85.8 | 1,419 | 28.3 dB | 8.0 s | 3 % | 2 % | 2.3 % | 3.9 % | 30 % | 7,280 / 18.0 h |
| Conversation | 31,777 | 35.6 | 1,065 | 36.3 dB | 2.8 s | 15 % | 9 % | 5.2 % | 5.1 % | 27 % | 9,831 / 14.9 h |

(SNR excludes digitally silent frames; Conversation audio has zeroed gaps, which inflated a first, naive SNR.)
"Read" is mostly single isolated words (40 % one-word clips, 29 % under 1 s).

Compared with the clean sources (`docs/DATA_SOURCE_QUALITY_REPORT.md`): overall median SNR 31 dB, between
Shrutilipi (26) and NPTEL/Kathbath (36–38); no invalid audio, no duplicates, 0.2 % clipped clips (lowest of all
sources), 0.18 % CTC-infeasible. So the source is **mixed, not uniformly poor**: about a quarter of it is as clean
as Kathbath by these measures.

## 2. Automatic checks — confirmed findings

1. **`<unintelligible>` tag bug**: 2,552 clips (3.4 %, 5.1 h) contain `<unintelligible>`; normalization turns it
   into the Latin word "unintelligible" inside the Hindi transcript. 667 clips of the approved selection are
   affected. Must be excluded before IndicVoices is used (proposal: drop these clips; selection → ~34.1 h).
2. No other markup in transcripts (searched `<…>`, `[…]`, `{…}`, `(…)`): only this tag.
3. Latin characters: 0.9 % of letters (English words written in Latin script inside Hindi). Unknown tokens
   0.0014 %.
4. Possible audio/transcript mismatch, measured as speaking rate outside 4–25 chars/s of active speech:
   2.5 % of the audio (Read 6.4 %, Conversation 5.1 %, Extempore 3.9 %). Selected subset: 0 % (filtered).
5. Short-clip share is high (Read/Conversation); the selection keeps only clips ≥ 1 s.

## 3. Selection applied (approved 2026-12-08)

`scripts/iv_select_clean.py` → `v1_hi_iv_clean` (index-only, audio stays in v1_train.pcm): SNR ≥ 35 dB,
6–20 chars/s, ≥ 40 % active speech, ≤ 10 % digital silence, ≥ 1 s, ≤ 5 min per speaker (seeded) →
17,965 clips, 35.1 h, 1,577 speakers (Conversation 14.9, Extempore 18.0, Read 2.3). Selected-subset SNR p50
42 dB (p5 35.6). A bandwidth measure (energy > 4 kHz) was tried and **rejected**: clean NPTEL also scores as
narrowband, so it does not separate good from bad audio.

## 4. Manual review — pending (owner)

I cannot listen to audio. Prepared: `exports/iv_audit_100/` — 100 clips drawn at random (seed 20261208) from
all 74,454 training clips (50 Extempore, 41 Conversation, 9 Read; 21 of them are in the selected 35 h), with
`review.tsv` columns for the owner: `audio_ok`, `transcript_matches` (Y/N/partly), `notes`. Earlier listening
packs: `exports/iv_clean_samples/` (30 selected + 10 rejected; owner: good).

Decision rule proposed for the review: if ≥ 10 % of the *selected* clips in the 100 (21 clips) or of the 40-clip
pack have transcripts that do not match, tighten the selection; do not drop the source because of a few bad clips.

## 5. Hypotheses (not tested)

* The owner's "noisy" impression was driven by the unselected ~97 h (median SNR 28 dB) and by Read clips of
  isolated words.
* Conversation clips may be telephone-like recordings; with digital-silence gaps removed they are among the
  cleanest by SNR, but this does not measure reverberation or codec artefacts.
