# Root-cause check: model or dataset? (2026-12-08, after E6)

Read-only checks: no training, no data changes. Script: `scripts/diag_listening.py`. Raw output: `experiments/diag/e6_resume_e5_3pass_pool293/diag_listening_ckpt_u007000.json`.

## Test A: is the model listening? (E6 ckpt_u007000, before the collapse)

For each clip (about 400 per set, 2–15 s), we computed the CTC loss per token in three conditions:

- **own:** the clip's own transcript.
- **other clip text:** the transcript of another clip of the same language and nearly the same length.
- **silence input:** the clip's own transcript, with the audio replaced by silence.

| Set | Language | Loss own | Loss other clip text | Loss silence input | Own < other (50 % = chance) |
|---|---|---|---|---|---|
| v1_val_clean | en | 2.91 | 3.02 | 6.68 | 53.7 % |
| v1_val_clean | hi | 3.02 | 3.06 | 3.30 | 57.1 % |
| v1_val_clean | hi-en | 3.36 | 3.50 | 4.76 | 65.0 % |
| train pool | en | 2.82 | inf (1 infeasible pair) | 6.67 | 61.1 % |
| train pool | hi | 3.00 | 3.04 | 3.31 | 60.4 % |
| train pool | hi-en | 3.41 | 3.67 | 4.58 | 70.3 % |

**Result:** the model barely tells a clip's real transcript from another clip's. For Hindi, even silence scores almost the same. The model has learned *when* someone is speaking and *which letters are common*, but not *what is said*. A model that is listening would prefer its own transcript on close to 100 % of clips. The result is the same on training clips and on validation clips.

## Test B: fp16 feature overflow (3,000 training clips)

- The largest mel energy was 13,773, below the fp16 maximum of 65,504.
- There were 0 non-finite features.
- The fp16 and fp32 log-Mel features differ by at most 0.17.

**Ruled out.**

## Test C: are audio and transcripts correctly paired? (all 154,615 pool clips, model-free)

Correlation between clip duration and transcript length:

| Source | Correlation | Shuffled pairing would give |
|---|---|---|
| NPTEL | 0.888 | 0.001 |
| Kathbath | 0.614 | 0.010 |
| Shrutilipi | 0.960 | 0.000 |
| MUCS | 0.742 | 0.009 |

**Pairing is correct.** Kathbath is lower because of the silence padding in read speech.

## Earlier evidence

- The source-level data audit found no invalid audio and no duplicates. The known label problems are small and already excluded or proposed for exclusion.
- On the same 9.5 h pilot data, a **1.9 MB DS-CNN+GRU** model reached CER **0.635**. Every Conformer variant levelled off at **0.77–0.78**: c_s 7.4 M, the hybrid h_v1_4x in Test 4, E2, E5 and E6.
- In E6, training CER equalled validation CER (0.775), so the model is not overfitting noisy data. It fails to learn even the data it trains on.

## Conclusion

The **dataset is not the main cause**: pairing, audio and labels checked out. The problem is in the **Conformer model or its training recipe**: it does not learn to use the audio. The exact cause is not yet known.

Candidate causes:

- **(a) Training recipe:** learning-rate schedule, batch size and warmup. Conformers are known to be sensitive to these, and the LR never decayed.
- **(b) Front-end design:** no normalisation inside the subsampling convolutions; the gradient spikes in E6 came from there.
- **(c) A code bug in the Conformer path:** for example in the streaming attention mask or the conv module.

## Proposed diagnostics (each needs approval; short; one question each)

| ID | Test | Data | Time | Answers |
|---|---|---|---|---|
| D1 | Synthetic "tone alphabet": each letter is a tone at a fixed frequency, random sequences, train h_v1_4x with the real training code, test on unseen sequences | synthetic | about 15 min | Can this model code learn to listen at all? If not, there is a code bug, (c). |
| D2 | DS-CNN+GRU control on E2's 9.5 h clean set, same pipeline, then Test A | E2 set | about 40 min | Confirms the data and pipeline can be learned. Gives a "listening" reference. |
| D3 | Same Conformer, full (non-streaming) attention, otherwise identical to E2 | E2 set | about 40 min | Is the streaming mask the blocker? |
| D4 | Same Conformer with a decaying LR and fp32 (no AMP) | E2 set | about 40 min | Is it the recipe, (a)? |
