# FAILURE_ANALYSIS.md — why every recording decodes to the same word

Status 2026-12-07: **symptom localized, root cause not yet isolated.** Controlled experiments are proposed below
and have NOT been run.

## Runs analysed

| Run | Data | Tokenizer | Result |
|---|---|---|---|
| `experiments/v1/stage1_ctc_spm2048_lr2p5e-4` (stopped at update ~6,100) | v1_train 497 h | spm 2048 | CER 0.990 @3k, 0.987 @6k; every hyp `और` then `so` |
| `experiments/v1/stage1_ctc_spm512_lr2p5e-4_wu1500` (stopped at ~3,900) | v1_train 497 h | spm 512 | CER 0.987 @3k; 300/300 hyps `so` |
| `experiments/hybrid_smoke/stage1_test4_v1_lr2p5e-4` (30 min cap) | pilot_v2_train 9.5 h | codepoint (101) | CER 0.998 @1k → 0.81 @1.5k → 0.766 @2,289 |

## Evidence 1 — raw outputs (tool: `scripts/diag_logits.py`, 6 v1_val clips: hi/en/hi-en × short/long)

| | spm512 @3,000 | Test 4 @2,289 |
|---|---|---|
| Cosine similarity of mean-pooled encoder outputs across clips | **0.99** | 0.78 |
| Cosine similarity of mean softmax across clips | **1.000** | 0.97 |
| Encoder std over time (per clip) | **0.10–0.20** | 0.61–0.74 |
| Blank frames | 98.1–99.8 % | 69–90 % |
| Unique argmax tokens per clip | 2 (blank + `so`) | 4–7 |
| Output by language | identical | Latin letters on English, Devanagari on Hindi |

Conclusion: the logits are almost identical for different audio, so the failure is **before** the decoder and
tokenizer mapping: the encoder output no longer depends on the input. (Per the master prompt §7C rule.)

## Evidence 2 — where the information disappears (4 long Hindi val clips)

Per layer: time-variation ratio (std over time / overall std) / cross-clip cosine of the mean vector.
Layer 0 = subsampling output, 1–12 = Conformer blocks.

| Run | 0 | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| Test 4 (learning) | 0.72/0.61 | 0.69/0.62 | 0.65/0.72 | 0.63/0.76 | 0.64/0.84 | 0.71/0.85 | 0.63/0.94 |
| spm512 @3k | 0.70/0.39 | 0.70/0.28 | 0.67/0.52 | 0.51/0.86 | 0.43/0.98 | 0.21/1.00 | **0.10/1.00** |
| spm2048 @6k | 0.34/0.98 | **0.03/1.00** | 0.04/1.00 | 0.05/1.00 | 0.07/1.00 | 0.52/1.00 | 0.15/1.00 |

Reading: in the spm512 run the lower layers still carry audio information and the upper layers (6–12) erase it.
Three thousand updates later (spm2048 run) the erasure has reached the front end. This is the typical progression
once a CTC model settles on the "output the token prior" solution: the gradient no longer rewards
input-dependent features, so they decay.

Loss is consistent with that: the plateau (~5.3–5.7 nats/token at V=512) is close to the entropy of the token
prior, i.e. the model predicts token frequencies, not speech. Test 4 sat on the equivalent plateau (~3.2 at V=101)
until ~update 1,000–1,500 and then left it.

## Ruled out (details in PROJECT_AUDIT.md §10)

Audio/transcript misalignment, blank id, CTC tensor layout, decoder, id mapping, streaming masks, feature overflow.

## Open hypotheses (each tested by changing one variable)

| # | Hypothesis | Supporting | Against |
|---|---|---|---|
| H1 | Subword targets (spm) are much harder to leave the plateau with than codepoints | Test 4 (codepoint) left it; both spm runs did not | Test 1 (8x, codepoint, pilot) also collapsed — but that was 8x |
| H2 | Data repetition: 9.5 h seen 18× lets the model memorize its way off the plateau; 497 h seen < 1× does not by update 3–6k | Test 4 escaped at ~12 passes over its data | — |
| H3 | V1 data composition (IndicVoices conversational, NPTEL lectures, Kathbath) is harder / noisier than the pilot sources | V1 sources differ from pilot | pairing verified correct |
| H4 | The 12 × 256 depth at lr 2.5e-4 is marginal (on the edge of collapse) | Test 3 (5e-4) collapsed on pilot; info loss starts in the deep layers | Test 4 at 2.5e-4 learned |

Next: the experiments in the plan (master prompt §8) — overfit test, then Test 4 settings on a V1 subset.
