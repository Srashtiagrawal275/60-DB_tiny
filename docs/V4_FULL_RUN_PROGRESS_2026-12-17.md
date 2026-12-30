# Report: Hindi / English / Hinglish speech-to-text, full training run (final results, 2026-12-18)

## Summary

- We continued training **Model 2** on the **full data set (338 hours, 13 sources)** instead of the 42.7 hours it was first trained on.
- The run started on 17 December at 10:44 on Kaggle (2 GPUs) and **finished at about 01:00 on 18 December**. It completed all 36,200 training steps, which is 5 passes over the data.
- **Final result: better than the original Model 2 on all 8 test sets, and better than our estimate in every language.**
  - Main test (Vaani) word accuracy: Hindi 60 % → **71 %**, Hinglish 56 % → **69 %**, English 52 % → **69 %**
  - Audio from other sources: Hindi (IndicVoices) 18 % → **50 %**, Hindi (NISP) 40 % → **65 %**, English (NISP) 25 % → **57 %**
- The model size has not changed: **about 20 MB on the phone**.
- All checkpoints are saved on Kaggle and Hugging Face. The final and best checkpoints are also on the laptop, checked by file fingerprint.

## Where we started (Model 2)

Model 2 was trained on 42.7 h, mostly Vaani. It did well on Vaani-style audio (Hindi 60 % word accuracy) but poorly on other recording sources (2–43 %). It had also nearly stopped improving, because it had seen its data about 7 times. The next step needed more and more varied data.

## What was done

| Step | Result |
|---|---|
| Data preparation | 338 h from 13 sources: Hindi 136 h, English 128 h, Hinglish 74 h. All checked: no damaged audio, no test speakers or test sentences in training. |
| Pilot runs (short test trainings) | The first data mix gave too little weight to Vaani. The mix was rebalanced: Vaani is now 35 % of training, and the run starts from Model 2 so nothing already learned is lost. |
| Data audit | Found and documented spelling and speaker imbalances in two sources (NISP, MUCS). A corrected data mix was prepared for an optional "polish" stage. Based on the final results it is probably not needed. |
| Infrastructure | 2-GPU training on Kaggle. Automatic saving every ~5 minutes, a backup copy every 10 minutes, automatic recovery from crashes. |
| Full run | 36,200 steps in about 14 hours over 2 Kaggle sessions. One memory crash in session 1 (about 2 minutes of training lost); fixed, then **0 crashes** in session 2. |

## Final results (training step 36,200)

*Word accuracy = 100 % − word error rate. Character accuracy = 100 % − character error rate. Higher is better.*

**Main test (Vaani: new speakers, all three languages):**

| Language | Model 2: word / character | **Final: word / character** | Gain (word) |
|---|---|---|---|
| Hindi | 60 % / 78 % | **71 % / 86 %** | **+11** |
| Hinglish | 56 % / 73 % | **69 % / 83 %** | **+13** |
| English | 52 % / 75 % | **69 % / 85 %** | **+17** |

**Other recording sources (where Model 2 was weak):**

| Test set | Model 2: word / character | **Final: word / character** |
|---|---|---|
| Hindi (NISP) | 40 % / 73 % | **65 % / 84 %** |
| English (NISP) | 25 % / 64 % | **57 % / 84 %** |
| Hindi (IndicVoices) | 18 % / 45 % | **50 % / 74 %** |
| Hinglish (MUCS lectures) | 43 % / 60 % | **64 % / 73 %** |
| English (People's Speech, non-Indian accents) | 2 % / 19 % | 9 % / 33 % (not our target users) |

**Progress across checkpoints (Vaani word accuracy, Hindi / Hinglish / English):**

| Training step | Hindi | Hinglish | English |
|---|---|---|---|
| Model 2 (start) | 60 % | 56 % | 52 % |
| 5,000 | 54 % | 50 % | 44 % |
| 10,000 | 62 % | 57 % | 46 % |
| 15,000 | 63 % | 59 % | 57 % |
| 20,000 | 66 % | 62 % | 62 % |
| 25,000 | 67 % | 65 % | 66 % |
| 30,000 | 69 % | 69 % | 66 % |
| 35,000 | 72 % | 69 % | 69 % |
| **36,200 (final)** | **71 %** | **69 %** | **69 %** |

The early dip (steps 5,000–7,500) was the model adjusting to the much larger and more varied data. From step 10,000 it improved steadily to the end, with small ups and downs between checkpoints.

## Which checkpoint to use

| Checkpoint | Vaani word accuracy (hi / hi-en / en) | Notes |
|---|---|---|
| Step 35,000 (marked "best" by the automatic rule) | 72 % / 69 % / 69 % | Lowest character error on the v1 test sets |
| Step 36,200 (final) | 71 % / 69 % / 69 % | Slightly better on NISP; nearly identical elsewhere |

The two are within normal measurement noise. The final choice will be made after the beam-search and phone-version checks below.

## Issues found and fixed

1. **Memory leak during training.** Memory slowly fills up during training (about 0.4 GB per minute). It crashed the first Kaggle session after about 3 hours.
   - Fix: training now saves and restarts itself every 40 minutes, with a memory guard.
   - Only about 2 minutes of training was lost. After the fix there were no further crashes.
   - The root cause is still to be investigated.
2. **Script mixing on NISP Hindi.** The model sometimes wrote Hindi words in English letters on this source. It peaked at 20 % of letters at step 7,500 and ended at **3.8 %**. The cause is a data imbalance in NISP (5× more English than Hindi from the same speakers).
3. **English on non-Indian accents** (People's Speech) stays low at 9 %. This is outside our target users (Indian speakers).

## Next steps

| What | Why |
|---|---|
| Beam-search decoding on steps 35,000 and 36,200 | Better text from the same model, no retraining |
| Accuracy check of the 20 MB phone (8-bit) version | Confirm the phone version keeps the same accuracy |
| Pick the final checkpoint | Based on the two checks above |
| Score that ignores script differences (कलर vs "color") | Fairer measure for loanwords |
| Optional polish stage (~1 h) | Only if script mixing becomes a problem; currently 3.8 % |

## Final result vs estimate

| Language | Estimate made during the run | **Achieved** |
|---|---|---|
| Hindi | 65–70 % | **71 %** |
| Hinglish | 60–65 % | **69 %** |
| English | 55–60 % | **69 %** |

All three languages beat the top of the estimate, before beam search or the polish stage, both of which were included in that estimate.

## Model facts

| | |
|---|---|
| Model | Model 2: streaming Zipformer2 (text appears while the person is speaking) |
| Size | 16.25 M parameters; **about 20 MB on the phone** (19.2 MiB after 8-bit compression, measured on a trained checkpoint); same size as the original Model 2. Runs about 19× faster than real time on a laptop CPU. |
| Languages | Hindi, English and Hinglish in one model; no language selection needed |
