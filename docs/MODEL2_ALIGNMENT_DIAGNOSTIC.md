# Phase 1: RNN-T alignment diagnostic, Model 2 (letters) vs Model 1 (BPE-1024)

Date: 2026-12-15. Script: `scripts/rnnt_alignment_diag.py`.
Output: `experiments/arch_redesign/archfit_20261214_r1/alignment_diag/` (`results.json`, `per_clip.jsonl`).

This check was read-only and ran on CPU in 595 s, on the final fit-test checkpoints (u3000).
The sha256 of each checkpoint was the same before and after the run:
- Model 2: `e88737bb…`
- Model 1: `72866e34…`

No training ran. No dataset or config was changed.

Sets:
- all 664 fit-test clips, which the models were trained on;
- every 8th clip of `v3_eval_vaani` (279 clips), which are new speakers.

## What was measured

1. **RNN-T Viterbi alignment of the reference.** This is the single most probable path of the correct transcript through the model's own lattice. It shows the frame (40 ms) in which the model emits each token.
2. **CTC forced alignment.** The same transcript is aligned using the same encoder's CTC head. This gives a second per-token timeline.
3. **Greedy decoding** (max 5 per frame, the official decoder): the frame where each output token is emitted.

The alignment routines were checked against brute-force enumeration on 200 random small cases each, with 200/200 matches.

A token counts as part of a "burst" when its frame holds 3 or more tokens.

## Results

| Measure (RNN-T alignment of the reference) | Model 2 trained clips | Model 2 new speakers | Model 1 trained clips | Model 1 new speakers |
|---|---|---|---|---|
| Frames that emit ≥ 1 token | 43.6 % | 41.8 % | **2.1 %** | **4.1 %** |
| Tokens per emitting frame | 1.10 | 1.24 | **8.20** | **4.10** |
| Tokens emitted in bursts (≥ 3 in one frame) | 2.5 % | 10.3 % | **97.4 %** | **86.4 %** |
| Tokens emitted in the first 10 % of the clip (≈ 10 % expected) | 9.4 % | 10.8 % | **48.0 %** | **33.3 %** |
| Clips with a frame holding ≥ 10 tokens | 4 / 664 | 1 / 279 | **477 / 664** | **84 / 279** |
| Largest number of tokens in one frame | 17 | 13 | 38 | 32 |
| Median gap between RNN-T and CTC token time | **0 ms** | **0 ms** | 1,320 ms | 840 ms |
| Tokens within 200 ms of the CTC time | 98.2 % | 96.7 % | 13.6 % | 19.1 % |
| Median signed gap, RNN-T − CTC | 0 ms | 0 ms | **−1,040 ms** (RNN-T is early) | −360 ms |

Greedy decoding shows the same picture:
- Model 2: 1.10 tokens per emitting frame; 2.4 % of tokens in bursts on trained clips and 2.6 % on new speakers.
- Model 1: 3.7 tokens per emitting frame; 89 % in bursts; 57 % of output tokens emitted in the first 10 % of the clip on trained clips, and 75 % on new speakers.

## Findings (measured)

1. **Model 2's RNN-T head follows the audio.**
   - It emits about one letter per emitting frame, spread evenly across the clip.
   - Its token times agree with its CTC head: the median difference is 0 ms, and 97–98 % of tokens fall within 200 ms.
   - This holds on new speakers too.
2. **Model 1's RNN-T head "recites".**
   - 97 % of its tokens come in bursts, in about 2 % of frames.
   - Half of the sentence is emitted in the first tenth of the clip, about 1 s ahead of where its own CTC head places the same token.
   - This confirms the explanation in `docs/MODEL1_BEAM_SEARCH_EVALUATION.md` for all 664 clips, where the earlier check covered only 21.
3. **The two models used the same encoder design, recipe and data.** Only the tokenizer and output vocabulary differ. The burst behaviour is therefore tied to the BPE-1024 + full RNN-T loss combination at this data size.
   This is consistent with the "sparse targets" explanation: about 6 frames per BPE token against about 2 per letter. However, this experiment does not prove that mechanism.
4. **On new speakers, Model 2's burst share rises** from 2.5 % to 10.3 %, and the median clip's busiest frame holds 3 letters instead of 2. Some bunching appears where the model is unsure. This is worth tracking during V3 training.

## Remaining uncertainties

- **The CTC timeline is not ground truth.** No word or phone timestamps exist for these clips. Agreement with CTC shows the two heads agree; it does not prove either is exactly on the audio.
  However, Model 2 emits evenly through the clip, while Model 1 emits half its tokens in the first 10 %, which no real speech does. That pattern supports the reading above.
- **The energy-based speech-span check was too loose to tell the models apart.** It found about 100 % of tokens inside the speech span for both. It is not used as evidence.
- **Only u3000 checkpoints were measured**, after 1 h of training data. Behaviour on 43 h of data may differ. Burst share will therefore be tracked during the V3 run (Phase 3).
- **On new speakers this was a 279-clip sample** (every 8th clip). NISP was not included.

## Conclusion for Phase 2

Nothing measured here argues against using Model 2's design (letters + RNN-T) for the V3 run. Its RNN-T alignment is healthy on the fit data.
For Phase 3, the burst share and tokens-per-emitting-frame on held-out data will be tracked at each kept checkpoint using this same script logic.
