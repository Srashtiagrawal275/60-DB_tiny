# V4 full run: data mix decision (2026-12-16)

## Evidence

**1. Pilot vs Model 2 at equal updates (u2000, RNN-T WER).** Settings identical except the training data.

| Test | Pilot (v4 mix, Vaani 30 %) | Model 2 (Vaani 70 %) |
|---|---|---|
| Vaani hi / hi-en / en | 0.59 / 0.61 / 0.70 | 0.49 / 0.51 / 0.53 |
| NISP hi / en | 0.73 / 0.79 | 0.69 / 0.80 |
| v1 hi / hi-en / en | 0.81 / 0.68 / 0.975 | 0.84 / 0.72 / 0.976 |

The pre-registered rule 1 failed at equal updates.

**2. Same comparison by hours of in-domain audio actually seen** (hours_seen × source share, from the logs).

| Model | Vaani hours seen | Vaani hi / hi-en / en | NISP-hi hours seen | NISP hi |
|---|---|---|---|---|
| Pilot u2000 | 44.5 | 0.59 / 0.60 / 0.70 | 0.9 | 0.73 |
| Model 2 u1000 | 53.0 | 0.72 / 0.73 / 0.72 | 4.5 | 0.87 |
| Model 2 u2000 | 104.5 | 0.49 / 0.51 / 0.53 | 8.8 | 0.69 |

Per hour of Vaani, the pilot learned at least as well. The other sources transfer positively: NISP Hindi was almost equal with one ninth of the NISP audio. At update 2000 the pilot was behind on Vaani because it had seen less Vaani, not because the other data hurt.

In a 64k-update run, Vaani is not starved at any share above about 30 %. Model 2's total Vaani exposure (204 h) is passed after about 7.6k updates at a 35.5 % share.

Model 2's Vaani WER flattened from u2500 to u4000 (en 0.51 → 0.48), around 4–7 passes over its 30 h of Vaani. It is data-limited, so more variety is the way forward.

**3. Transcript audit (all 13 sources).**
- Script conventions are consistent. Hinglish has English words in Latin letters in both Vaani and MUCS. Hindi sources write loanwords in Devanagari, the same as Vaani Hindi. English is Latin only.
- No digits. The apostrophe is the only punctuation.
- Speaking rate:
  - Typical: 6–11 characters/s.
  - Fast: Shrutilipi 13.2 (news bulletins), NPTEL 12.1.
  - Slow: MUCS "en" 6.2 (the clips relabelled English from MUCS).

**4. Per-source label-quality probe** (`experiments/v4/source_probe/`, 150 clips per source; RNN-T CER).
- For the pilot, CER on clips it trained on is about the same as on clips it never saw, for every source (largest gap 0.05, cv27 hi). It is not memorising, and no source has labels it cannot fit.
- Pilot CER on its own training clips: Kathbath 0.31, Vaani 0.35–0.43, Shrutilipi 0.36, NISP en 0.37, IndicVoices 0.46, NPTEL 0.48, MUCS 0.47–0.59.
- No source is an outlier that should be dropped. Shrutilipi's fast speech is learnable (0.36).
- Model 2 has never seen CV21, NPTEL, Shrutilipi, IndicVoices or Kathbath, and is clearly worse there (for example Shrutilipi 0.60 vs 0.37, NPTEL 0.64 vs 0.47). This confirms its narrow data.
- On Vaani clips that were NOT in Model 2's training (a fair comparison), Model 2 u4000 is better than the pilot u2000: CER 0.30 vs 0.39 (hi) and 0.32 vs 0.48 (hi-en). It has seen 4.6× more Vaani audio.

## Decision

1. **Data:** `v4_full_w4` = all 13 sources (337.7 h unique), with Vaani listed 4× and NISP Hindi 2×.
   - One pass = 463.9 h: hi 182 h, hi-en 120 h, en 162 h.
   - Shares: Vaani 35.5 %, MUCS 15.2 %, NISP 6.7 %, other sources 42.6 %.
   - Vaani goes up from 30 % to 35.5 %. It is the only source with all three languages and the closest to real use. Going higher would repeat its 41 h more than about 40 times over the run, which risks overfitting to its speakers.
   - Checks passed: 0 unreadable or silent clips, 0 unknown characters, 0 test speakers or transcripts, 0 bad durations.
2. **Warm start from Model 2 u4000.**
   - Loaded from Model 2: weights, CMVN, optimizer moments.
   - Fresh from this config: the learning-rate schedule (Eden, lr_batches 7500, lr_epochs 3.5, one epoch = 464 h).
   - Continued: the counters (update 4000, 291.7 h seen).
   - Tested with 2 processes: lr 0.04186 matches the hand calculation; the loss starts at 1.4, so Model 2's knowledge loaded.
3. **No augmentation.** The augmented pilot learned far slower (loss 3.09 vs 1.94 at u800) and was killed out of memory (exit code -9).
4. **Run:** 68,000 updates in total (64,000 new, about 10 passes). Evaluations at 5000, 7500, 10000 and so on. A kept checkpoint every 5,000 updates, and the resume checkpoint every 250.

## Checks during the run

- **u5000** (first evaluation, about 1,000 new updates): Vaani within 0.03 WER of Model 2 u4000 (hi 0.40, hi-en 0.44, en 0.48). A short dip from the data change is allowed. If it is worse by more than 0.03, stop and review.
- **u7500–u10000:** better than Model 2 u4000 on NISP and v1, and at least equal on Vaani.
- **Overfitting:** if Vaani test WER gets worse at 2 evaluations in a row while the training loss falls, add SpecAugment when the run resumes.
