# Day report: 17 December 2026

## Summary
- **Full training run started and is 57 % complete** (update 20,750 of 36,200 at 18:38). It runs on Kaggle with 2 GPUs and should finish around **00:15–00:30 tonight**.
- The run continues training **Model 2** (it starts from Model 2's saved weights) on the **full data set: 338 h from 13 sources**, used as 464 h per pass with Vaani repeated. Model 2 was trained on 42.7 h.
- **Latest result (update 20,000): better than Model 2 on all 8 test sets.**
  - Main test (Vaani) word accuracy: Hindi 60 % → **66 %**, Hinglish 56 % → **62 %**, English 52 % → **62 %**.
  - English improved the most (+10 points). It was the weakest language and is now level with Hinglish.
- No crashes since 14:15. Every checkpoint is saved on Kaggle and Hugging Face, and the first ones are also on the laptop.

## Done today
1. **Full run launched (10:44)** on Kaggle, 2 × T4 GPUs, 5 passes over the data (36,200 updates).
   - It starts from Model 2 (update 4,000), checked by file fingerprint, so nothing Model 2 already learned is lost.
   - The two GPUs are about 1.9× faster than one: 1.3 s per update instead of 2.4 s.
2. **Data audit** after the update 7,500 check:
   - Found a speaker imbalance in NISP: 5× more English than Hindi from the same speakers.
   - Found inconsistent spelling in MUCS: English words are sometimes written in Devanagari, sometimes in English letters.
   - A **balanced data mix** (496 h) was built and checked for a possible short "polish" stage. It is not used yet. Details: `docs/V4_DATA_DECISION.md`.
3. **Memory problem fixed.** The training program slowly fills memory (about 0.4 GB per minute). It crashed the first Kaggle session at about 14:00 (update 10,850).
   - About 100 updates (~2 minutes of training) were lost.
   - Fix: training now saves and restarts itself every 40 minutes, with a memory guard. Since then: **0 crashes** in about 4.5 hours.
4. **Model size measured** on a real phone export: **about 20 MB** (8-bit compressed). It runs about 19× faster than real time on a laptop CPU, and its accuracy matches the uncompressed model (similarity 0.9997).
5. **Reports written:** Model 2 progress report, full-run progress report, data decision note.

## Results

*Word accuracy = 100 % − word error rate. Character accuracy = 100 % − character error rate. Higher is better.*

**Main test (Vaani: new speakers, all three languages), at update 20,000:**

| Language | Model 2: word / character | **Now: word / character** | Gain (word) |
|---|---|---|---|
| Hindi | 60 % / 78 % | **66 % / 81 %** | +6 |
| Hinglish | 56 % / 73 % | **62 % / 77 %** | +6 |
| English | 52 % / 75 % | **62 % / 81 %** | **+10** |

**Other recording sources (where Model 2 was weak):**

| Test set | Model 2: word / character | **Now: word / character** |
|---|---|---|
| Hindi (NISP) | 40 % / 73 % | **55 % / 78 %** |
| English (NISP) | 25 % / 64 % | **45 % / 79 %** |
| Hindi (IndicVoices) | 18 % / 45 % | **41 % / 68 %** |
| Hinglish (MUCS lectures) | 43 % / 60 % | **53 % / 62 %** |
| English (People's Speech, non-Indian accents) | 2 % / 19 % | 8 % / 31 % (not our target users) |

**Progress through the day (Vaani word accuracy):**

| Update | Hindi | Hinglish | English |
|---|---|---|---|
| Model 2 (start) | 60 % | 56 % | 52 % |
| 5,000 | 54 % | 50 % | 44 % |
| 10,000 | 62 % | 57 % | 46 % |
| 15,000 | 63 % | 59 % | 57 % |
| 17,500 | 65 % | 61 % | 58 % |
| **20,000** | **66 %** | **62 %** | **62 %** |

The early dip (updates 5,000–7,500) was the model adjusting to the much larger and more varied data. Since update 10,000 it has improved steadily.

## Points to watch
- At update 20,000, **NISP Hindi and the MUCS Hinglish lectures were slightly worse** than at 17,500 (by 1.5 and 5.6 word-accuracy points). This happened once before (update 12,500) and recovered at the next check.
- **Script mixing on NISP Hindi:** the model sometimes writes Hindi loanwords in English letters (7 % of letters now, 3 % at update 17,500, 20 % at the worst point). If this does not settle by the end of the run, the polish stage on the balanced data is the planned fix.

## Next steps

| When | What |
|---|---|
| Tonight (~00:15–00:30) | Full run completes, with a final evaluation |
| Tomorrow | Copy all checkpoints to the laptop; pick the best checkpoint across all evaluations |
| Tomorrow (only if needed, needs approval) | Short polish stage (~1 h) on the balanced data |
| Then | Beam-search decoding (better text from the same model, no retraining); accuracy check of the 20 MB phone version; final evaluation report |

## Expected final result (estimate)
Earlier estimate for Vaani word accuracy at the end of the run: Hindi 65–70 %, Hinglish 60–65 %, English 55–60 %. At update 20,000, Hindi and Hinglish are already inside these ranges and **English is above its range**, with 43 % of the run still to go.

## Model facts

| | |
|---|---|
| Model | Model 2: streaming Zipformer2 (text appears while the person is speaking) |
| Size | 16.25 M parameters, **about 20 MB on the phone** |
| Languages | Hindi, English and Hinglish in one model; no language selection needed |
