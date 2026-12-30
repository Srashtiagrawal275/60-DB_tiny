# Plan to make Model 2 more accurate, with NO language model (simple version, 18 December 2026, revision 2)

Owner decision (18 Dec): **no external language model.** If the app needs a second, separate model to get good
results, the product depends on it, and the two must always be shipped, updated and tested together. All accuracy must
come from the speech model itself. Revision 1 of this plan (with a language model) is replaced by this one.
Measurements behind this plan: `docs/ACCURACY_IMPROVEMENT_PLAN.md`, sections 1.1–1.4.

## Where we are

Main test (new speakers), share of words right: Hindi **71 %**, Hinglish **69 %**, English **69 %**. Goal: about **80 %**.

## What our tests showed (short)

1. **The model has not studied enough.** On recordings it practised ~20 times it still gets 27 % of words wrong. The
   main limit is training, not "too little data".
2. **It was still improving when training stopped.**
3. **Most mistakes are spelling slips on words it knows** (for example बैग instead of बैगन, "shelfs" instead of
   "shelves").
4. **Its built-in "next letter predictor" sees only the last 2 letters.** Inside the model, the part that guesses the
   next letter looks only at the previous 2 letters. That is far too little to spell a Hindi or English word well.
   This is why it makes spelling slips. It can be fixed inside the model.
5. **Some training labels are wrong or inconsistent** (MUCS text with words that are not in the audio; यहां / यहाँ written
   both ways).
6. **We had ~420 hours of good Vaani audio unused.** It is now being prepared (step 2 below).

## The plan: 6 steps, all inside the speech model

| # | What we do | Why it helps | Extra size on the phone |
|---|---|---|---|
| 1 | **More good data**: add ~420 h of unused Vaani (Hindi 148 h, Hinglish 267 h, English 3 h). **Running now on Kaggle.** | The model can train longer without memorising, on audio closest to real use | none |
| 2 | **Clean the labels**: use the current model to find training clips whose text does not match the audio, and remove the worst ones (each source checked separately, samples reviewed). Also write the same word one way everywhere (यहां / यहाँ). | Wrong or inconsistent answers teach the model wrong things | none |
| 3 | **Give the letter predictor a longer memory**: from the last 2 letters to the last 8 letters (about one word) | Directly targets spelling slips. The new part starts at zero, so the model starts exactly as good as today and can only learn from there | about 6,000 numbers, less than 0.1 MB |
| 4 | **Train much longer**: continue Model 2 for about 8 more rounds over the bigger data, then let it "settle" at a low learning speed | Fixes the main problem (not enough training) | none |
| 5 | **Average the last few checkpoints** into one final model | A standard trick that removes noise between checkpoints; usually +0.5–1.5 % | none |
| 6 | **Only if step 4 stops improving**: a slightly bigger model, still about 20 MB on the phone | More "brain" for three languages | stays ~20 MB |

What we deliberately do **not** do:
- No language model (owner decision).
- **No heavy augmentation** (added noise, echo). Our test showed the model is under-trained, not over-trained, and the
  earlier augmented pilot learned far slower. We will add light augmentation only if the model starts memorising.
  The rule: Vaani test gets worse two times in a row while training loss falls.
- **No new architecture or tokenizer.** Model 2 works. We improve it, we don't replace it.

**Optional later:** beam search (it uses only the model itself, so it adds no dependency), worth about +1–2 % for free at the end.

## Order and time

| When | What | Where |
|---|---|---|
| Now (running) | Step 1: prepare the new Vaani data | Kaggle CPU (no GPU time) |
| Same 1–2 days | Step 2: label check and cleaning; step 3: predictor change, tested on the laptop | Laptop |
| Then, about 1 week | Step 4: long training on 2 GPUs, checked every 2,500 updates against today's model | Kaggle GPU (about 1 week of free quota) |
| End | Step 5: checkpoint averaging + final test report | Laptop |

**Safety rules**
- Every change is tested before the long run:
  - The predictor change must give **exactly the same output** as today's model before training continues.
  - Cleaning removes only clips that clearly don't match, and we listen to samples first.
- During training we compare with today's model at every check. If 3 checks in a row show no improvement, we stop and rethink.

## Expected result (estimate)

| Language | Now | Goal after steps 1–5 |
|---|---|---|
| Hindi | 71 % | **76–80 %** |
| Hinglish | 69 % | **74–78 %** |
| English | 69 % | **73–77 %** |

Without a language model, the gain must come from training, data and the predictor, so the estimate is a little lower
than with one. We will report the real numbers at every check. English stays the hardest language, because good Indian
English recordings are rare. If English stays behind, the next step is more English data (more Common Voice India
recordings).

## Size and production

- The phone model stays about **20 MB**, one single model and nothing else to ship.
- It still works fully offline and writes while the person is speaking.
