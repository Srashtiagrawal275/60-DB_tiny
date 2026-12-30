# Model 1 — beam-search decoding evaluation (2026-12-15)

Evaluation only: no training, no weight change, CPU only (Model 2 / the fit test kept the GPU). Question: is Model 1's
RNN-T CER of ≈ 0.53 caused by greedy decoding or by the trained model?

**Answer (measured):** both, but mostly the model. The best decoder (multi-token beam 8) lowers CER from **0.528 to
0.399** (−24 % relative) and WER from 0.580 to 0.428; that is still far above the same checkpoint's CTC output
(CER 0.07–0.09) and above the fit-test PASS line (≤ 0.20 per language). Cause found in the model: the RNN-T head emits
tokens in **bursts of 8–25 tokens inside one 40 ms frame** (often the whole sentence at the clip start) instead of
following the audio. All numbers below are a memorisation diagnostic on training clips, not word recognition.

## 1. Checkpoint identity
`experiments/arch_redesign/archfit_20261214_r1/C2_zf2_bpe1024/best.ckpt` = update 3,000 (final) of fit-test run 1
(Zipformer2 `zf2_c17` + BPE-1024, RNN-T 1.0 + CTC 0.3). sha256 `6a2679ae…2da75` before **and after** the evaluation
(unchanged). Tokenizer `tokenizers/spm_bpe1024_v3_v1` (copy in the run dir).

## 2. Data and configuration
Same 664 clips the fit test uses (`arch_fit_v1`, sha256 `12d3fb48…`; en 250 / hi 227 / hi-en 187). Each clip encoded
once (batch 1, eval mode, fp32, CPU 4 threads); all decoders ran on the identical encoder output. CER/WER with the
project's `src/evaluation/metrics.py`. Greedy-max5 at batch 1 reproduces the fit test's logged value (0.5276 vs 0.5271
batched; the difference is the last-frame padding effect). Script `scripts/model1_beam_search_eval.py`; outputs
`experiments/arch_redesign/archfit_20261214_r1/beam_eval_model1/{results.json, per_clip.jsonl}`.

## 3. Decoders (implementation)
| Name | What |
|---|---|
| greedy max5 (official) | existing `_greedy_frames`, ≤ 5 non-blank tokens per frame |
| greedy max30 | same, ≤ 30 per frame (tests the truncation hypothesis) |
| modbeam 4/8/16 | icefall `modified_beam_search`: per frame, top-`beam` over (hypotheses × tokens), duplicates merged by log-add, **≤ 1 non-blank per frame**, final pick by log-prob / length. Verified: width 1 = greedy limited to 1 token/frame on 6/6 clips |
| beam 4/8/16 (multi) | icefall `beam_search` (Graves 2012 Alg. 1 as in icefall): pop best hypothesis, blank-extension → B, top beam+1 non-blank extensions → A (log-add merge), next frame when B has ≥ beam hypotheses better than A's best; **several tokens per frame allowed**. Added safety cap of 400 pops per frame (hit on 10 / 17 / 40 frames of ~92,000 for widths 4 / 8 / 16) |

Predictor state is exact in all searches: the stateless predictor's state is the last 2 tokens of each hypothesis,
starting from the training start context `[-1, blank]`.

Why the multi-token search is needed: the model's own Viterbi alignment of the reference (21 clips checked) puts
**0 tokens on 2,979 of 3,045 frames** and the rest in bursts — max tokens in a single frame 7–25 per clip, in several
clips the whole transcript at frame 0. A ≤ 1-token-per-frame search cannot follow such a model; a ≤ 5 greedy truncates.

## 4. Results (664 clips)
| Decoder | CER all | WER all | Hindi CER / WER | English CER / WER | Hinglish CER / WER | exact clips | adj. repeated-word errors | clips w/ repeated phrase | looping clips | incomplete clips | ms / clip (decoder only) | total s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy max5 (official) | 0.528 | 0.580 | 0.517 / 0.576 | 0.530 / 0.587 | 0.535 / 0.578 | 153 | 61 | 21 | 37 | 287 | 58 | 39 |
| greedy max30 | 0.698 | 0.767 | 0.695 / 0.753 | 0.677 / 0.770 | 0.719 / 0.776 | 176 | 472 | 40 | 74 | 261 | 66 | 44 |
| modbeam 4 (≤1/frame) | 0.671 | 0.737 | 0.655 / 0.731 | 0.664 / 0.733 | 0.690 / 0.746 | 36 | 19 | 1 | 3 | 442 | 88 | 59 |
| modbeam 8 | 0.649 | 0.715 | 0.630 / 0.712 | 0.646 / 0.713 | 0.667 / 0.720 | 38 | 22 | 3 | 5 | 419 | 131 | 87 |
| modbeam 16 | 0.638 | 0.709 | 0.620 / 0.703 | 0.635 / 0.708 | 0.657 / 0.714 | 39 | 20 | 1 | 3 | 395 | 197 | 131 |
| beam 4 (multi) | 0.414 | 0.442 | 0.369 / 0.402 | 0.428 / 0.458 | 0.440 / 0.463 | 239 | 21 | 5 | 12 | 246 | 207 | 137 |
| **beam 8 (multi)** | **0.399** | **0.428** | 0.361 / 0.394 | 0.393 / 0.428 | 0.437 / 0.457 | 248 | 28 | 7 | 18 | 207 | 432 | 287 |
| beam 16 (multi) | 0.420 | 0.451 | 0.354 / 0.386 | 0.399 / 0.436 | 0.496 / 0.520 | 255 | 41 | 7 | 20 | 197 | 1,077 | 715 |
| *reference: CTC head, same checkpoint (fit-test log)* | — | — | 0.080 / 0.150 | 0.093 / 0.189 | 0.070 / 0.129 | | | | | | | |

Encoder time (shared): 285 s for 664 clips; whole evaluation 1,806 s. Definitions: *looping* = an n-gram (2–4 words)
immediately repeated in the hypothesis but not in the reference, or a character repeated ≥ 5 times, or hypothesis
> 1.5 × reference length; *incomplete* = hypothesis < 60 % of reference characters (truncation or wrong short output).
("en" clips include MUCS English-dominant code-mixed clips, hence some Devanagari in English references.)

## 5. Examples (greedy max5 vs beam 8 multi)
Beam 8 vs greedy per clip: 266 better (CER −0.05 or more), 54 worse, rest similar; **103 clips recovered exactly**;
286 clips fail (CER > 0.3) under every decoder.
- Recovered: "उदाहरण के लिए header primary menu secondary menu आदि" — greedy "…header tits" → beam exact.
  "structure और block layout पर वापस जायें" — greedy "structure" → beam exact.
  "type करें dot slash function dot sh" — greedy "…dot slash functions" → beam exact.
- Beam worse: "quick filter quick filter box में gchempaint type करें" — greedy "quick filter box में gchem page for this
  molecule" (0.57) → beam "quick filled" (0.80). "balls and sticks balls and sticks space filling space filling" — beam
  adds a third "balls and sticks" (0.56 → 0.69).
- All fail: "हम हमारा index dot php इस्तेमाल करेंगे …" → every decoder "हम हमारा index dot php" (stops, 0.86).
  "और added chapter two in history html master branch में है" → "और added friendly" (0.77).
- The "white table" clip ("at the front there is a white table and red plastic chair"): greedy max5 repeats once
  (0.47); greedy max30 loops (5.25); modbeam 16 "…white colour seul" (0.40); **beam 4 multi exact (0.00)**; beam 8 multi
  repeats once (0.47); beam 16 multi loops (1.89). Larger beams did **not** reliably remove the repetition here.

## 6. Does beam search materially improve CER/WER?
Yes, measurably, but not enough: multi-token beam 8 −0.13 CER absolute (0.528 → 0.399), +95 exact clips. Gains saturate
at width 4–8; width 16 is worse overall (Hinglish 0.437 → 0.496) and 2.5× slower. The ≤ 1-token-per-frame search
(icefall's usual one) is **worse** than greedy (0.64–0.67), as expected for a model that emits in bursts. No decoder
reaches the fit-test PASS line; by the pre-registered rule (greedy RNN-T primary) Model 1 stays **FAIL**, and this
decoding study does not change that verdict.

## 7. Do looping errors decrease?
Partly. Beam 8 multi vs greedy max5: clips with a repeated phrase 21 → 7, looping clips 37 → 18, adjacent repeated words
61 → 28. But they rise again with width 16 (20 looping, 41 repeated words), and greedy with a looser per-frame limit
loops much more (74 clips, 472 repeated words). Looping is a property of the trained RNN-T head (burst emission driven
by its 2-token predictor), which search only partly masks.

## 8. Recommended next experiment
1. **Read-only alignment check of Model 2** (letters, RNN-T PASSED in the fit test at CER 0.066–0.074): run the same
   Viterbi tokens-per-frame analysis. If its emissions follow the audio (≈ 1 token per 1–2 frames) while Model 1's
   burst, that confirms the explanation — BPE's sparse targets (≈ 6 frames per token) let the full RNN-T loss learn
   "recite at the start" alignments on memorised data. Minutes, no training.
2. If confirmed, carry **letters (C1)** into the stage-2 V3 pilot as the primary arm (it passes with its own RNN-T),
   and treat BPE + RNN-T as needing an alignment remedy before reuse (candidates, each a separate approved run:
   icefall-style smoothed "simple" loss / pruned-RNN-T equivalent, an emission-delay penalty, or a larger CTC weight).
No change to the fit-test rules or verdicts is proposed.
