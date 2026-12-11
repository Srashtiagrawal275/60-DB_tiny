# Data source quality report — 2026-12-08

Audit of every clip of every source that is used or approved for training: 247,637 clips, ~432 h, measured
from the packed audio actually read by the trainer. Script `scripts/data_source_audit.py` (read-only);
per-clip results `data/audit/clip_audit.jsonl`, per-source summary `data/audit/source_audit.json`.

Measures: SNR = 95th − 10th percentile of 25 ms frame energies (digital silence excluded); silence = frames
< noise floor + 10 dB; edge silence = leading/trailing audio > 30 dB below the clip's loudest frame; clipping =
clip with > 0.05 % samples at full scale; cps = transcript characters per second of *active* speech;
CTC feasibility for preset `h_v1_4x` (4× subsampling = 25 frames/s, codepoint tokenizer): frames needed =
tokens + adjacent repeated tokens. Percentiles are p5 / p25 / p50 / p75 / p95.

## 1. Summary table

| Source | Clips | Hours | Groups | SNR dB p50 (p5–p95) | Silence % | Clipped clips | Exact audio dups | CTC infeasible |
|---|---|---|---|---|---|---|---|---|
| en_nptel (≤3 h/course) | 62,190 | 132.1 | 47 courses | 35.6 (22.1–47.7) | 32.3 | 3.8 % | 0 | **0.97 %** |
| hi_kathbath | 25,518 | 39.2 | 73 speakers | 37.5 (23.8–51.7) | 26.4 | 1.5 % | 0 | 0 |
| hi_shrutilipi_v1 | 18,554 | 34.5 | 5 shards | 26.0 (17.0–37.0) | 27.9 | **8.2 %** | 0 | 0.005 % |
| hi_shrutilipi_v2 (new) | 18,568 | 34.4 | 5 shards | 26.0 (16.8–36.3) | 27.8 | **10.7 %** | 0 | 0.005 % |
| hien_mucs_v1 | 48,353 | 87.7 | 515 speakers | 46.1 (31.9–64.3) | **36.0** | 0 % | 0 | 0.05 % |
| hi_indicvoices, all in v1_train | 74,454 | 131.9 | 2,041 speakers | 31.1 (17.3–55.3) | 29.6 | 0.2 % | 0 | 0.18 % |
| … selected (v1_hi_iv_clean) | 17,965 | 35.1 | 1,577 | 42.2 (35.6–60.8) | 22.5 | 0.3 % | 0 | 0 |
| … not selected | 56,489 | 96.8 | 2,017 | 27.9 (16.5–50.1) | 32.1 | 0.2 % | 0 | 0.24 % |

No source has invalid audio (no all-zero clips; manifests report 0 decode errors) and no source has exact audio
duplicates, inside or across sources.

| Source | Duration s (p5/p50/p95) | Chars p50 | Words p50 | cps p50 (p5–p95) | cps outliers (<4 or >25) | Norm. changed | Latin share |
|---|---|---|---|---|---|---|---|
| en_nptel | 1.5 / 6.8 / 17.0 | 92 | 17 | 17.1 (11.4–28.0) | 3.6 % | 93 % (case/punct.) | 100 % |
| hi_kathbath | 3.5 / 5.3 / 8.5 | 57 | 12 | 11.7 (8.2–16.5) | 0.2 % | 0 % | 0 % |
| hi_shrutilipi_v1 | 2.6 / 6.2 / 12.6 | 100 | 19 | 18.1 (14.2–25.6) | 4.1 % | 0 % | 0 % |
| hi_shrutilipi_v2 | 2.6 / 6.2 / 12.4 | 99 | 19 | 18.1 (14.3–24.5) | 3.1 % | 0 % | 0 % |
| hien_mucs_v1 | 2.6 / 5.6 / 12.6 | 55 | 11 | 11.9 (7.3–16.6) | 1.5 % | 12 % | 34 % |
| hi_indicvoices (all) | 0.7 / 5.6 / 15.6 | 65 | 14 | 13.2 (6.6–22.8) | 2.5 % | 3.4 % | 0.9 % |

Unknown-token rate under the Test 4 codepoint tokenizer: ≤ 0.006 % in every source.

## 2. Confirmed findings

1. **IndicVoices `<unintelligible>` tags become a fake word (bug, must fix before using IndicVoices).**
   2,552 IndicVoices clips (5.1 h, 3.4 %) contain `<unintelligible>`; text normalization strips the brackets and
   keeps the English word, e.g. `भिया एक unintelligible का कीवी …`. 667 of these clips are in the approved
   35 h selection. The model would learn to emit "unintelligible" in Latin letters for unclear Hindi. Not in E5
   (IndicVoices is not in the 293 h pool). Proposed fix: drop tagged clips from training (the transcript is
   incomplete there), leaving 34.1 h selected.
2. **MUCS clip lengths are artificial; most clips carry leading silence.** 99.1 % of MUCS clips last a whole
   number of seconds + 0.55 s; 56 % start with ≥ 0.25 s of near-silence (p50 0.30 s, p95 0.70 s), and 36 % of
   all MUCS audio is silence (highest of all sources). Clean otherwise (highest SNR, no clipping). Effect on
   training: none on the transcript, but the quantized lengths made the old sampler build one-source batches
   (see `docs/E5_EXPERIMENT_PLAN.md` §1).
3. **MUCS is prompt-read speech with repeated sentences.** 48,353 clips have 42,041 distinct transcripts;
   3,528 transcripts repeat (up to 190×, e.g. "enter दबाएं"), 3,063 of them across different speakers. Fine
   for acoustics, low lexical variety; not a defect.
4. **NPTEL English is the tightest for CTC.** At 4× subsampling and character tokens, NPTEL needs a median
   of 1.7 encoder frames per label (p5 1.15); 12.7 % of NPTEL clips have < 1.3 frames per label (Shrutilipi 6–7 %,
   IndicVoices 2.7 %, MUCS 0.6 %, Kathbath 0.1 %). 604 NPTEL clips (0.97 %) cannot be aligned at all. The
   trainer drops clips with more tokens than frames, but it does not count adjacent repeats, so **135 pool clips
   (134 NPTEL) stay in training with an impossible alignment**; `CTCLoss(zero_infinity=True)` gives them zero
   loss and zero gradient. Harmless but wasted; small fix: count repeats in the feasibility filter.
5. **Shrutilipi (news radio) is the noisiest clean source**: median SNR 26 dB (others 35–46), 8–11 % of clips
   have clipping, fast speech (18 chars/s), 488–490 clips per part repeat another transcript (news phrases)
   and ~300 per part repeat a transcript from the other Shrutilipi part. Usable, but it is the weakest Hindi
   audio and contributes 69 h of the 143 h Hindi.
6. **Kathbath is the cleanest Hindi**: SNR 37.5 dB, constant 0.03 s lead silence, no normalization changes,
   no repeats, short read sentences (3.5–8.5 s).
7. **Speaker/group overlap with validation/test**: none for any source (checked by `scripts/full_make_pool.py`
   on ids and groups; Shrutilipi v2 additionally checked for audio-hash and transcript leakage, 90 clips removed).
   Caveat already known: Shrutilipi has no speaker ids; its newsreaders also appear in the pilot test set.

## 3. Hypotheses (not tested)

* The NPTEL CTC tightness (finding 4) makes English the hardest language to leave the blank stage. E2
  learned with 40 % NPTEL, so it is not sufficient to cause collapse; it may slow English down.
* MUCS leading silence and quantized lengths are a recording-tool artefact (fixed padding before speech);
  they should not hurt a shuffled sampler.

## 4. Recommendations (each needs approval; none applied)

1. Before any run that includes IndicVoices: exclude the 2,552 tagged clips (or fix normalization to drop the
   tag *and* the clip). Rebuild `v1_hi_iv_clean` without them.
2. Count adjacent repeats in the trainer's CTC feasibility filter (removes 135 zero-loss clips). This changes
   the training set slightly, so do it as its own step, not inside E5.
3. Keep Shrutilipi but monitor per-source validation; it is the first candidate for down-weighting if Hindi
   underperforms.
4. Do not remove any source wholesale: no source shows invalid audio, duplicates or systematic mismatch.

## 5. Follow-up investigations and actions (owner decisions 2026-12-08, afternoon)

### 5.1 Exclusions applied (approved) — `scripts/make_exclusions_2026_12_08.py`
Every excluded clip is listed with its reason in `data/exclusions/exclusions_2026-12-08.jsonl` (2,687 lines);
summary in `data/exclusions/summary_2026-12-08.json`. No audio, manifest or existing packed set was changed;
new index-only sets were written instead.

| Reason | Clips | Of which in the 363 h pool |
|---|---|---|
| `iv_unintelligible_tag` (all IndicVoices training clips with the tag) | 2,552 | 667 |
| `ctc_infeasible_repeats` (tokens + adjacent repeats > encoder frames) | 135 (134 NPTEL, 1 MUCS) | 135 |

Result: `v1_hi_iv_clean_v2` = **17,298 clips, 33.68 h, 1,573 speakers** (was 17,965 / 35.11 h / 1,577);
`v1_clean_pool_hi143_v2` = **190,346 clips, 361.45 h** (hi 141.73 / en 132.06 / hi-en 87.66; was 191,148 /
362.95 h). Verified: no excluded id and no "unintelligible" left in either set.

The 134 NPTEL clips are **not mis-transcribed**: alignment score p50 0.97 (all NPTEL 0.94); they are short
(p50 1.5 s), fast speech at the trainer's 25 chars/s ceiling, 37 courses. CTC at 40 ms frames with character
targets cannot place the extra blank needed between repeated letters, so the alignment cannot be fixed in the
data; only a finer frame rate or larger tokens would help (model decision, not made here).

### 5.2 Other placeholder conversions (checked in every packed set, train/val/test)
* Only one other placeholder family is converted into ordinary words: **NPTEL editorial marks**
  `(Refer Time: mm:ss)` → "refer time 18 21", plus `[vocalized noise]`, `[laughter]`, `[FL]`.
  25 clips in the 363 h pool (`data/exclusions/proposed_2026-12-08.jsonl`). **Not excluded — needs a decision**
  (recommendation: exclude; same defect class as `<unintelligible>`).
* `v1_val` (best-checkpoint selection set, frozen) contains 27 IndicVoices clips whose references include
  "unintelligible". Left unchanged for comparability; `v1_val_clean` (decision set) has none.
* MUCS (Spoken-Tutorial-style programming lectures) has the opposite issue: symbols are *deleted* by
  normalization (`c + +` → `c`, `while _ loop` → `while loop`) in 1,885 training clips and 161 MUCS test clips.
  If the speaker said "plus"/"underscore", the reference misses words. Not a placeholder; flagged for a later
  normalization review, no action taken. `<स्पेस>`/`<सेमीकोलन>` tags (3 clips) become the spoken words, which
  matches the audio.
* NPTEL fillers (`uh`, `um`, `uhh`) and real words (`noise`, `music`, `overlap`) are genuine speech, not tags.

### 5.3 Shrutilipi clipping (no data removed)
37,122 Shrutilipi clips: 29.2 % have ≥ 1 full-scale sample, 9.4 % have > 0.05 % clipped samples, 2.23 % > 0.5 %,
0.23 % (~85 clips) > 2 %. Among clipped clips the median clipped share is 0.16 % (p95 1.4 %). Clipping is
**clustered**: ~80 % of clipped clips are next to another clipped clip (consecutive rows of a bulletin), so whole
broadcasts were recorded too hot; it occurs in every shard (6.6–18.1 %, worst shard 00144). Clipped clips have
the same SNR, speaking rate and length as unclipped ones. Listening pack: `exports/shrutilipi_clipping_samples/`
(5 severe > 2 %, 5 moderate, 5 mild, 5 unclipped). Recommendation: keep the source; optionally drop only the
~85 clips above 2 % after listening.

### 5.4 MUCS leading silence (no trimming)
Lead silence p50 0.30 s (p95 0.70 s); trailing p50 0 s, p95 1.18 s, p99 2.92 s; lead + trail = 4.7 % of a
clip at the median. The leading part is true silence (RMS p50 −72 dBFS vs −23.5 dBFS for the speech), and it is
a **speaker habit**: per-speaker median lead silence is < 0.1 s for 25 % of the 503 speakers with ≥ 20 clips and
> 0.3 s for 55 % (within-speaker std 0.28 s). For CTC this is extra blank frames, not a label error; trimming
is not recommended. Listening pack: `exports/mucs_silence_samples/` (5 long-lead, 5 long-trail, 5 typical).
