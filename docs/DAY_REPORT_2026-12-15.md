# Day report: 15 December 2026

## Done today
1. **Four-model fit test finished.** Each model trained on the same 1 h of audio.
   - Model 2 (Zipformer2 + letters): **PASS**, about 7 % letter error on its training clips.
   - V3 Conformer: almost passed.
   - Model 1 (BPE) and the old GRU: failed.
   - Details: `experiments/arch_redesign/archfit_20261214_r1/FIT_TEST_RESULTS.md`.
2. **Beam search on Model 1.** It lowered the error from 53 % to 40 %, but the model still fails.
   - Details: `docs/MODEL1_BEAM_SEARCH_EVALUATION.md`.
3. **Alignment check.** Model 1 "recites" the sentence in bursts. Model 2 writes letter by letter, following the audio.
   - Details: `docs/MODEL2_ALIGNMENT_DIAGNOSTIC.md`.
4. **Model 2 training on the full V3 data (42.7 h) started**, as approved: augmentation off, 4,000 updates.
   - Directory: `experiments/v3_zf2/m2_v3_r1_20261215/`.
   - The test sets share no clips, speakers or sentences with the training data (checked, `DATA_SPLIT.json`).

## Results so far: new speakers, main (RNN-T) output, CER / WER

| Update | Vaani hi | Vaani en | Vaani hi-en | NISP hi | NISP en |
|---|---|---|---|---|---|
| 500 | 0.73 / 0.86 | 0.76 / 0.93 | 0.77 / 0.89 | 0.76 / 0.93 | 0.83 / 0.97 |
| 1,000 | 0.56 / 0.72 | 0.47 / 0.72 | 0.59 / 0.73 | 0.69 / 0.87 | 0.63 / 0.91 |
| 1,500 | 0.33 / 0.53 | 0.39 / 0.64 | 0.40 / 0.55 | 0.44 / 0.75 | 0.56 / 0.87 |
| 2,000 | 0.29 / 0.49 | 0.27 / 0.53 | 0.31 / 0.51 | 0.36 / 0.69 | 0.39 / 0.80 |

- This is the first time in the project that a model recognises real words from unseen speakers.
- It is not usable yet: about half the words are still wrong on Vaani, and more on NISP.
- About half of the Vaani test clips describe the same pictures as some training clips, so the Vaani numbers are a little flattering. NISP and v1 are the harder tests.

## Problems and fixes
- **GPU memory overflow into system RAM.** The 4 GB GPU was too small for 72 s batches, so the driver spilled about 7 GB into RAM. The run became slow and was stopped once by the system.
  - Fixed with 36 s batches × 8 (the same 288 s of audio per update, owner-approved).
- **My mistake:** I stopped the run during the update 2,000 evaluation, before its checkpoint saved. 500 updates (~30 min) were lost. From now on I stop only after a checkpoint has been saved.
- **Slow memory growth in the training program.** It is handled by restarting at checkpoints. To investigate after the run.
- **Logging bug.** The training loss shown right after each pass over the data is too low (a logging error only; training is not affected). To fix after the run.

## State at end of day
- The run stops after the **update 2,500 checkpoint**.
- 1,500 updates (~2.5–3 h) are left for tomorrow, resuming from that checkpoint.

## If update 4,000 passes: rough timeline to a fully trained model (estimate)

| Step | Time |
|---|---|
| Finish this run + final report | 1 day |
| Build the bigger dataset (a few hundred hours; more Vaani hi / hi-en; find more Indian English) and check it | 2–3 days |
| Move data and code to the bigger laptop / GPU (upload + setup) | about 1 day (depends on upload speed and data size) |
| Full training | about 1–2 days on a strong GPU (24 GB class); about 6–7 days on this laptop |
| Evaluation + report | about 1 day |
| **Total** | **about 6–8 working days** with a strong GPU |

These figures are estimates. The training time is scaled from this laptop's measured speed (about 57 s of audio processed per second), assuming about 300 h × 25–30 passes over the data. Each step needs owner approval.
