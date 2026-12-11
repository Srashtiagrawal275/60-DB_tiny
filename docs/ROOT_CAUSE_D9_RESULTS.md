# D9 results: Common Voice Hindi probe (2026-12-10). VERDICT: SHORTCUT CONFIRMED

**Setup:**
- Pre-registered in `experiments/rootcause/d9_provenance/D9_PREREGISTRATION.md` (sha256 8a5f325f…).
- Read-only evaluation of existing checkpoints. No training.
- **Data:** official Common Voice 27.0 Hindi (archive checksum verified) → `v1_cv27_hi_probe`:
  - 2,685 clips, 3.80 h, 352 speakers;
  - filters identical to the English selection;
  - evaluation only.
- Probe files sha256-verified unchanged after evaluation.

| CV **Hindi** speech | D6 u3000 | D4 u3000 | D6 u2000 |
|---|---|---|---|
| **Hypotheses mostly Latin** | **93.6 %** | 11.8 % | **99.2 %** |
| Reversal penalty | **−0.12** | 0.18 | −0.04 |
| own > other | 72.6 % | 70.9 % | 59.5 % |
| CER / char accuracy | 0.823 / 17.8 % | 0.780 / 22.0 % | 0.837 / 16.3 % |
| Devanagari share, speech frames | 87.3 % | 88.4 % | 82.5 % |
| Latin share, non-speech frames | 82.3 % | 53.4 % | 87.3 % |

**Pre-registered rule:** CONFIRMED if D6 mostly-Latin ≥ 50 % AND ≥ D4 + 30.
- Result: 93.6 % ≥ 50 and 93.6 ≥ 11.8 + 30 → **SHORTCUT CONFIRMED**.

## Interpretation

**1. D6 maps the Common Voice recording channel to English output, regardless of the spoken language.**
- On CV Hindi it writes Latin letters on 94 % of clips. On Kathbath Hindi it writes Latin on 0 %.
- D4, which never saw CV, writes mostly Devanagari on the same CV Hindi clips (only 11.8 % Latin).
- So the English output comes from D6's CV training, not from the audio being unusual.

**2. It is not listening on these clips.**
- The reversal penalty is ≤ 0: time-reversed audio gives the same or better fit.
- Even the non-speech frames of CV clips push toward Latin (82 % vs D4's 53 %). The background or channel alone signals "English".

**3. This explains D6's Svarah failure.**
- The English it gained on CV speakers was largely channel recognition, not English listening.
- Adding a second English source created a second English channel; it did not remove the shortcut.

**4. The speech-frame Devanagari share stays high (87 %) while full-utterance hypotheses are 94 % Latin.**
- The frame-subset probe and the full-context decoding disagree.
- The hypothesis-level measure is the decision-relevant one.

## Implication for the next experiment (not started)

- Adding English sources alone will not fix this. **Each English-only source becomes an "English channel".**
- The fix must make the channel uninformative:
  - (a) **the same channels in both languages**: CV Hindi together with CV English in training;
  - (b) **channel augmentation** on all clips.
- Success test (unchanged): Svarah (unseen channel) passes **and** CV Hindi is written in Devanagari **and** the Hindi gate holds.

No training has been started.
