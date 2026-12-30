# Model 2 progress report: Hindi / English / Hinglish speech-to-text (2026-12-17, updated 2026-12-18)

> **Update 18 December:** after training on the full 338 h, Model 2's Vaani word accuracy is now **Hindi 71 %, Hinglish 69 %, English 69 %**. See the last section. The sections below describe the original 42.7 h model.

## Summary

Model 2 is our best speech-to-text model so far. It was trained on only **42.7 hours** of audio, about **13 %** of the 338 hours we have prepared. It runs on the phone and transcribes live while the person is speaking.

On our main test set (Vaani: new speakers the model never heard in training):

| Language | Word accuracy | Character accuracy |
|---|---|---|
| Hindi | **60 %** | **78 %** |
| Hinglish (Hindi + English mixed) | **56 %** | **73 %** |
| English | **52 %** | **75 %** |

*Word accuracy = 100 % − word error rate. Character accuracy = 100 % − character error rate.*

## The model

| | |
|---|---|
| Type | Zipformer2 streaming model: it outputs text while the person speaks, not only at the end |
| Size | 16.25 million parameters; **about 20 MB on the phone** (19.2 MiB after 8-bit compression, measured; target ~20 MB). Runs about 19× faster than real time on a laptop CPU. |
| Languages | Hindi, English and Hinglish in one model; no language setting needed |
| Training data | 42.7 h: Vaani 30 h (10 h per language), MUCS Hinglish 8 h, NISP 4.7 h |
| Training | 4,000 training steps on the laptop GPU (RTX 3050) |

## Accuracy at each training stage

Word accuracy on new speakers. The model improved steadily at every checkpoint:

| Training steps | Vaani Hindi | Vaani Hinglish | Vaani English | NISP Hindi | NISP English |
|---|---|---|---|---|---|
| 1,000 | 28 % | 27 % | 28 % | 13 % | 9 % |
| 2,000 | 51 % | 49 % | 47 % | 31 % | 20 % |
| 3,000 | 56 % | 52 % | 50 % | 38 % | 22 % |
| **4,000** | **60 %** | **56 %** | **52 %** | **40 %** | **25 %** |

## Full results at 4,000 steps

| Test set | Word accuracy | Character accuracy | Notes |
|---|---|---|---|
| Vaani Hindi | 60 % | 78 % | same recording style as training, new speakers |
| Vaani Hinglish | 56 % | 73 % | |
| Vaani English | 52 % | 75 % | |
| NISP Hindi | 40 % | 73 % | |
| NISP English | 25 % | 64 % | |
| v1 Hinglish (MUCS lectures) | 43 % | 60 % | recording sources not in training, or only a little |
| v1 Hindi (IndicVoices) | 18 % | 45 % | |
| v1 English (People's Speech) | 2 % | 19 % | |

Character accuracy is much higher than word accuracy because most mistakes are small spelling errors inside a word (for example रहे vs रहै). The model hears the speech mostly correctly; a few wrong letters make the whole word count as wrong.

## Why such a small amount of data worked

- **Focused data.** 70 % of Model 2's training was Vaani, which has all three languages, recorded on phones, the closest to real use.
- **Fair comparison.** We trained a second model on a much bigger, more varied mix (147 h). After the same number of steps (2,000), Model 2 was ahead on Vaani by 10–17 percentage points of word accuracy. The bigger mix was only slightly ahead (3–4 points) on the other recording sources.

## Limits

1. **Narrow data.** It does well on audio similar to its training and poorly on other recording sources (v1 sets: 2–43 % word accuracy).
2. **It is nearly at its limit.** From 2,500 to 4,000 steps, Vaani accuracy grew by only 3–4 points, because the model has seen its 42.7 h about 7 times. More gains need more data.
3. **English on other accents and recordings is the weakest area.**

## Update (2026-12-18): full training run completed

Model 2 was trained further on all 338 h from 13 sources. It started from the 4,000-step model above, so nothing it had learned was lost. The run used Kaggle, 2 × T4 GPUs, for 36,200 steps (5 passes over the data, about 14 hours). It finished at about 01:00 on 18 December. Full details: `docs/V4_FULL_RUN_PROGRESS_2026-12-17.md`.

**Final word / character accuracy, before vs after:**

| Test set | Model 2 (42.7 h) | **Model 2 after full run (338 h)** | Gain (word) |
|---|---|---|---|
| Vaani Hindi | 60 % / 78 % | **71 % / 86 %** | +11 |
| Vaani Hinglish | 56 % / 73 % | **69 % / 83 %** | +13 |
| Vaani English | 52 % / 75 % | **69 % / 85 %** | +17 |
| NISP Hindi | 40 % / 73 % | **65 % / 84 %** | +25 |
| NISP English | 25 % / 64 % | **57 % / 84 %** | +32 |
| v1 Hinglish (MUCS lectures) | 43 % / 60 % | **64 % / 73 %** | +21 |
| v1 Hindi (IndicVoices) | 18 % / 45 % | **50 % / 74 %** | +32 |
| v1 English (People's Speech) | 2 % / 19 % | 9 % / 33 % | +7 |

- The improvement is on **every test set**, and largest on the recording sources Model 2 was weakest on. This fixes limits 1 and 2 above.
- English, the weakest language before, is now level with Hinglish on Vaani (69 %).
- The model size is unchanged: about 20 MB on the phone.
- Next: beam-search decoding, an accuracy check of the phone version, and the final choice between the step 35,000 and step 36,200 checkpoints (they are within 1 point of each other).
