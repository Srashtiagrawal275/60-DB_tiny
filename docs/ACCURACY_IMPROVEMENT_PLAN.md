# Accuracy improvement plan for Model 2 (decision document, 2026-12-18)

> **Revised 2026-12-18 (owner decision): NO external language model.** Production must not depend on a second
> model. Decisions D4 (language model) and the LM columns of section 4 are withdrawn. The current plan is
> `docs/ACCURACY_IMPROVEMENT_PLAN_SIMPLE.md` (revision 2): data + label cleaning + a longer predictor context (2 → 8
> letters, zero-initialised, so it starts out function-identical) + longer training + checkpoint averaging. The
> evidence in section 1 still holds.

Question from the owner: beam search alone gives about +1–2 points, which is not enough for a production model. How do we
get the best accuracy in all three languages? Do we need more data (which data?) and/or more training epochs?

**Decision: yes to both, in this order of impact.**
1. **More training.** The model is clearly under-trained. This is the biggest lever.
2. **A text-only language model with beam search.** This is the cheapest lever and runs in parallel.
3. **Targeted data.** Unused in-domain Vaani audio, cleaned labels and more Indian English. This makes the longer training
   safe and closes the English gap. More data of random kinds would not help.

Everything below was measured on the final checkpoint (u36200) today. Scripts and raw outputs are in
`experiments/v4/accuracy_investigation/`.

## 1. Evidence

### 1.1 The model cannot even fit its own training data (under-training)
250 training clips per source were decoded with the final model (`seen_vs_unseen.py`). Vaani clips were heard about
20 times in training (×4 weight × 5 epochs).

| Source | WER on clips it **trained on** | WER on **new speakers** (test) | Gap |
|---|---|---|---|
| Vaani Hindi | 27.5 % | 29.0 % | 1.5 |
| Vaani Hinglish | 28.2 % | 30.6 % | 2.4 |
| Vaani English | 25.1 % | 30.8 % | 5.7 |
| NISP Hindi | 31.4 % | 34.6 % | 3.2 |
| NISP English | 39.5 % | 42.7 % | 3.2 |
| IndicVoices Hindi | 46.8 % | 50.4 % | 3.6 |
| MUCS Hinglish | 36.9 % | 35.7 % | −1.2 |

A well-trained model reaches a much lower error on data it has studied 20 times than on new speakers. Here the two are
almost equal, which is the textbook sign of **under-fitting**: the limit is training, not the amount of data. More data
alone would give little. More (and better-scheduled) training is the first lever.

### 1.2 It was still improving when the run ended
Word error rate in the last 6,200 updates (u30000 → u36200): Vaani Hindi 30.6 → 29.0, English 33.9 → 30.8, Hinglish
31.2 → 30.6, NISP English 47.9 → 42.7, NISP Hindi 37.4 → 34.6, IndicVoices 52.8 → 50.4. The learning rate ended at 0.0145,
still about one third of its peak (0.045), so the usual final "settling" phase at a low learning rate never happened.
The run processed about 2,700 hours of audio in total. Published recipes for models of this type and size typically
process about 10 times more.

### 1.3 Where the remaining errors are (full test sets, u36200)

| Test set | WER | Spelling near-miss | Script swap (कलर vs color) | Other wrong word | Missing word | Extra word |
|---|---|---|---|---|---|---|
| Vaani Hindi | 28.9 % | **40 %** | 4 % | 35 % | 17 % | 4 % |
| Vaani Hinglish | 30.6 % | 33 % | **16 %** | 27 % | 20 % | 5 % |
| Vaani English | 30.8 % | 23 % | 7 % | **46 %** | 17 % | 6 % |
| NISP Hindi | 34.6 % | 33 % | 7 % | 35 % | 17 % | 7 % |
| NISP English | 42.7 % | 33 % | 3 % | **46 %** | 10 % | 9 % |

- Only **0.8–2.2 % of test words were never seen** in the training transcripts, and **86–93 % of all errors are on known
  words**. A language model built from text can therefore help a lot. In English, 55 % of the near-miss outputs are not
  even real words ("lowers", "shelfs").
- Part of the "error" is **spelling convention, not a mistake**. Training labels themselves are inconsistent (यहां/यहाँ,
  आयेंगे/आएंगे, बहोत/बहुत, यह/ये, पे/पर). Ignoring only nukta and chandrabindu already moves Vaani Hindi from 28.9 % to
  27.3 % WER. Script swaps alone are 16 % of Hinglish errors (about 4.7 points).
- **MUCS labels are partly broken.** On its own training clips the model "misses" 45–58 % of the error words. The
  transcripts contain words the audio does not (segment misalignment). This is noise in training.

### 1.4 Data available but not used

| Data | Available | Used now | Unused |
|---|---|---|---|
| Vaani Hindi (train split, usable) | 128 h | 14.5 h | **~113 h** |
| Vaani Hinglish (train split, usable) | 223 h | 15.2 h | **~207 h** |
| Vaani English (train split, usable) | 11.85 h | 11.5 h | ~0 h |
| Vaani validation split (speaker-disjoint from our test speakers) | hi 71 h / hi-en 125 h / en ~5 h | 0 | all |
| Common Voice English, India accent (CV27) | ~125 h | ~59 h (CV21 + CV27) | ~60 h (hard to download: 95 GB archive) |

Vaani is the closest data to real use (phone recordings, many states, all three languages), and we used only about 10 % of
it. **English is the scarce language.** Vaani English is fully used, and English shows the largest seen/unseen gap (5.7).

## 2. Decisions

| # | Decision | Why |
|---|---|---|
| D1 | **Continue training Model 2 from u36200 for about 8 more epochs** with a fresh learning-rate cycle that decays to a low value at the end | Under-fitting (1.1), still improving (1.2), LR never annealed |
| D2 | **Add unused in-domain Vaani before D1** (Hindi + Hinglish, balanced; English from the validation split), and lower Vaani repetition from ×4 to about ×1–2 | Without new data, 8 more epochs would repeat Vaani about 50 times → over-fitting risk; Vaani is the target domain |
| D3 | **Clean the labels**: drop MUCS clips whose text is longer than the audio can hold, keep the MUCS "Hindi" drop, one spelling convention (nukta / chandrabindu / loanword script) for training targets | Inconsistent labels cap accuracy and waste capacity (1.3) |
| D4 | **Build a text-only language model + beam search** on the laptop, in parallel with D1–D3 | 86–93 % of errors are on known words; English near-misses are often non-words |
| D5 | **Report two scores from now on**: strict (as today) and production (spelling-convention and script insensitive) | A user does not see यहां vs यहाँ as an error; the manager should see both |
| D6 | **Not now**: bigger model, new tokenizer, new architecture | Capacity is not yet the proven limit; only change after D1 shows a plateau |

## 3. Plan

| Phase | What | Where | Time | Gate (go / no-go) |
|---|---|---|---|---|
| 0 | Language model (from training transcripts only; test sentences excluded) + beam search; production score | Laptop | 1–1.5 days | Gain measured on the same test sets, both scores |
| 1 | Data v5: download + pack unused Vaani on Kaggle (too large for the laptop: ~55 GB raw, ~37 GB packed), apply the audit rules, label cleaning (D3), speaker checks vs test sets | Kaggle (CPU) + HF | 1–2 days | 0 test-speaker overlap; data check 0 issues; 20-clip listening sample per new set |
| 2 | Continued training from u36200 on v5 data, ~8 epochs, LR re-warm then decay to low, same safety system (segments, backups, memory guard) | Kaggle 2×T4 | ~22–26 GPU-hours (~1 weekly Kaggle quota) | Eval every 2,500 updates vs u36200; stop if 3 evals in a row show no gain |
| 3 | Only if phase 2 plateaus: more capacity within ~20 MB (quantize the remaining fp32 parts, then add layers), or distillation from a large teacher | Later | — | Separate decision |

Phases 0 and 1 run at the same time, so phase 2 can start in about 2 days.

## 4. Expected result (estimate, to be confirmed by measurement)

Vaani word accuracy, strict score:

| Language | Now | After phase 2 (training + data) | After phase 0 too (LM + beam) |
|---|---|---|---|
| Hindi | 71 % | 74–78 % | 77–82 % |
| Hinglish | 69 % | 72–76 % | 75–80 % |
| English | 69 % | 72–76 % | 75–80 % |

The production score (spelling and script insensitive) is expected to be a further 2–5 points higher, most for Hinglish.
These ranges come from the measured trends above, not from a guarantee. Each phase has a gate, so nothing larger is started
unless the previous step proved its gain.

## 5. Risks and constraints

- **Kaggle GPU quota** (about 30 h per week): phase 2 uses about one week's quota.
- **Storage**: about 37 GB of packed new Vaani audio. The HF private repo already holds about 40 GB; the space limit must
  be checked before upload, with a Kaggle private dataset as the fallback. The laptop is not used for this (C: 12 GB, D: 3.4 GB free).
- **English** stays the scarcest language. If phase 2 leaves English behind, the next English source is the remaining
  CV27 India data (a 95 GB streaming download, needs a separate approval).
- **Vaani test caution**: test speakers are new, but they describe the same kinds of pictures as training speakers, so
  Vaani numbers are slightly flattering. NISP and v1 remain the independent checks.
