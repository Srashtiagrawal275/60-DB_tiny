# E3 report — E2 with only the tokenizer changed to SentencePiece-512, 2026-12-08

Run `experiments/diag/e3_spm512_v1clean` (config `configs/e3_spm512_v1clean.yaml`), 10:33–11:15,
41.8 min, 3,075 optimizer updates = 25 passes over `v1_e2_train_clean` (9.50 h). Exited normally, empty stderr.

Only change vs E2: `tokenizer_artifact: tokenizers/spm512_v1.json`. `tokenizers/spm512_v1.model` is a byte-identical
copy of the tokenizer of the collapsed 497 h run `experiments/v1/stage1_ctc_spm512_lr2p5e-4_wu1500`
(sha256 541fe99fb2008b60c7d275ab48470edb4b7691a5e3935917134317aab3db2973, built from v1_train text).
Unavoidable side effects: CTC output layer 101 → 512 ids (20.0 M params); 0 training clips dropped as
CTC-infeasible (E2: 11 of 5,114). Seed, data order, model, LR, schedule, batch, augmentation identical.

**Verdict: FAIL — collapse.** The fail criterion is met at the end: 55.8 % of v1_val_clean outputs are identical
(the empty string). Pass criteria at update 2,000 all missed except time-variation: CER 0.985 (≤ 0.90 ✘),
0.3 % distinct (≥ 50 % ✘), layer-12 time-variation 0.44 (≥ 0.3 ✔), not falling ✘.

## E2 vs E3 on v1_val_clean (macro CER, distinct outputs, most frequent output)

| Update | E2 codepoint CER | E2 distinct | E3 spm512 CER | E3 distinct | E3 most frequent output (share) |
|---|---|---|---|---|---|
| 0 | 1.026 | 99.9 % | 2.130 | 100 % | random (CER > 1: each random piece prints several chars) |
| 500 | 1.000 | 1.0 % | 1.000 | 0.06 % | empty (100 %) |
| 1,000 | **0.767** | 94 % | 0.985 | 0.3 % | "इस" (49 %) |
| 1,500 | 0.772 | 99.5 % | 0.983 | 0.3 % | "इस" (48 %) |
| 2,000 | 0.808 | 90 % | 0.985 | 0.3 % | "इस" (46 %) |
| 2,500 | 0.829 | 91 % | 0.987 | 1.0 % | "इस" (23 %) |
| 3,000 | 0.768 | 99.6 % | 0.993 | 0.5 % | empty (56 %) |

E3 mean output length: ~1 token per clip from update 1,000 on (E2: 24–34). v1_val (with noisy People's Speech /
IndicVoices) shows the same: E3 0.992–0.999 vs E2 0.80–0.91. E3 best.ckpt = update 1,500 (v1_val 0.9918).

## Encoder vs output layer

| Update | E2 layer-12 time-var | E3 layer-12 time-var | E2 blank frames | E3 blank frames |
|---|---|---|---|---|
| 500 | 0.18 | 0.16 | — | — |
| 1,000 | 0.55 | 0.21 | 77.9 % | 99.3 % |
| 1,500 | 0.65 | 0.28 | | |
| 2,000 | 0.65 | 0.44 | | |
| 2,500 | 0.65 | 0.53 | | |
| 3,000 | 0.66 | 0.62 | 78.5 % | 99.1 % |

The encoder recovered slowly: at update 3,000 E3's time-variation (0.62) is almost E2's (0.66). The CTC output did
not follow: 99 % blank frames, mean softmax output nearly identical across clips (cos 0.9994 vs E2 0.98). So in E3
the encoder learned slower, and the model stayed stuck in the "blank + one frequent piece" CTC solution.

Training CTC loss is not comparable between E2 and E3 (different targets); E3: 5.27 (500) → 5.07 (1,500) →
4.92 (3,000), still falling slowly. Gradients: 61 records, 6 clipped, 0 skipped, 0 non-finite.

## Reading

* The same recipe and data learn with codepoint (E2) and collapse with SentencePiece-512 (E3). The tokenizer is a
  sufficient cause of the collapse seen in the 497 h spm512/spm2048 runs; data quality/scale is not required to
  explain it (E2 showed clean V1 data does not collapse with codepoint).
* Not shown: that spm512 can never work. The encoder was still improving and the loss still falling at 25 passes;
  a longer run, larger batch, or lower LR might let the output layer leave the blank solution. Earlier Test 1
  (codepoint, LR 5e-4) collapsed too, so LR and tokenizer both matter.
* Likely mechanism (hypothesis, not tested): with 512 pieces each target piece is rarer and covers more audio
  frames, so the blank/one-frequent-piece shortcut is cheaper for CTC and harder to escape on 9.5 h.

## Artifacts

Milestone checkpoints 0/500/1,000/1,500/2,000/3,000, best.ckpt (1,500), last.ckpt, predictions every 500 updates in
`eval_hyps/`, `diag_log.jsonl`, `train_log.jsonl`, `stdout.log`. Tokenizer artifact `tokenizers/spm512_v1.{json,model}`
(new). All 327 files in `docs/ARTIFACT_INVENTORY_2026-12-07.sha256` verified unchanged after the run.

No next step started; any further run needs owner approval.
