# V5 decoder, training audio and padding investigation

22 December 2026 · Local diagnostic · No training, deployment, weight or default decoder changes

## Decision

Keep greedy streaming as the default. Test width-four beam search as an optional final pass on independent material, including noisy phone audio, after optimizing runtime. Do not switch to CTC alone or automatically replace है. Verify training speech and labels with native listeners first. The goal remains below 10% WER for each language.

## Fixed 300-clip development panel

Each clip was encoded alone, without other clips' padding. Greedy matched the saved Python offline output on 300/300, including all edit counts. We compared seven methods on the same encoder outputs. Candidate generation did not use the references. Both RNN-T searches allow five emitted symbols per encoder frame. The new beam keeps four hypotheses, merges matching prefixes by log addition and prunes weak expansions. There is no external language model.

| Method | WER | CER | Correct हैं /109 | False हैं | Correct है /294 |
|---|---:|---:|---:|---:|---:|
| Greedy | 31.60% | 16.19% | 0 | 0 | 280 |
| Beam 4 | 30.67% | 15.67% | 3 | 3 | 279 |
| Full RNN-T rescoring | 30.69% | 15.64% | 3 | 3 | 279 |
| Beam candidates with 20% CTC | 30.74% | 15.62% | 11 | 2 | 278 |
| CTC greedy | 36.57% | 16.00% | 45 | 20 | 257 |
| One-word alternatives, RNN-T | 31.58% | 16.18% | 3 | 3 | 278 |
| One-word alternatives, 20% CTC | 31.38% | 16.14% | 12 | 3 | 278 |

The full-sequence methods compare negative log likelihoods across alignments. Beam rescoring pools greedy with the final beam candidates. The targeted experiments consider each single है/हैं flip in greedy text separately. The combined score uses 80% RNN-T and 20% CTC. The score does not account for different sentence lengths beyond the model probabilities. False हैं counts any insertion or incorrect substitution to हैं. The 300-clip sample contains fewer forms than the larger [prior analysis](V5_HAIN_INVESTIGATION.md).

| WER by language | Greedy | Beam 4 | 20% CTC beam rescoring | Beam minus greedy, 95% interval in points |
|---|---:|---:|---:|---:|
| English | 38.05% | 36.23% | 36.54% | −2.87 to −0.78 |
| Hindi | 28.00% | 26.85% | 26.49% | −2.19 to −0.14 |
| Hinglish | 29.52% | 29.46% | 29.70% | −0.94 to +0.84 |

Beam saved 41 word edits over 4,392 words. It helped 65 clips and hurt 30. The pooled paired interval was −1.52 to −0.35 percentage points using 5,000 bootstrap resamples of speaker groups. The Hinglish interval includes zero. These exploratory comparisons share development data and do not establish independent generalization.

Median CPU decoding time per recording was 41.36 ms for greedy and 178.89 ms for beam. Rescoring added a median 176.74 ms. Timings exclude feature extraction and encoding, with three concurrent workers. These are offline measurements, not phone latency.

## Training audio and listening

Local PCM matched the saved pilot digests on all 12,000 rows. All 12,000 original and normalized labels matched the pilot records. All audio digests were distinct. No recording was entirely silent. These checks establish artifact identity only.

The sample is balanced within eight sources, up to 20 clips per form per source, exactly one labeled target in each sentence, seed 659. RNN-T recognized 42/133 हैं and 129/133 है. CTC recognized 81/133 and 125/133 respectively. RNN-T recognized 18/20 हैं from MUCS, 2/20 from IndicVoices and 0/34 across the two Vaani groups. These are small, selected training examples. Differences can reflect source, acoustics, labels, position or language. They cannot establish which cause dominates.

The [24-clip blind review](../reports/v5_decoder_audit/training_review.html) has three examples per source, selected to include controls and failures. Listen before revealing the training text. Use two independent Hindi listeners and adjudicate disagreements. The embedded audio must stay local. Compare against the [16 development examples](../reports/v5_hain_replay/listen.html). Human validation is pending.

## Padding

The [controlled check](../reports/v5_decoder_audit/padding.csv) replayed the 21 previously changed clips and 21 duration- and language-matched controls. Each comparison used the same target waveform, valid length and a silent second row. The second row set the padded extent to match either the original 90-second grouping or the alternate 12-clip grouping. Valid input features were identical. Encoder values differed and all 21 flagged transcripts changed between extents. None of the 21 control transcripts changed between these two extents. One control differed when evaluated alone. The run with the original extent matched all 42 archived transcripts. This demonstrates padding sensitivity on selected examples. The responsible layer has not been isolated. Use unpadded inference for release scoring until a length-aware batched implementation passes regression checks. No change was made to the live browser path.

## Evidence and reproduction

[Per-language metrics](../reports/v5_decoder_audit/summary.csv) · [Per-clip metrics](../reports/v5_decoder_audit/panel.csv) · [Training integrity](../reports/v5_decoder_audit/training_integrity.json) · [Training results by source](../reports/v5_decoder_audit/training_summary.csv)

From the project root, use the .venv310gpu interpreter to run scripts/v5_decoder_audit.py followed by scripts/summarize_v5_decoder.py, scripts/v5_pilot_audio_check.py, scripts/v5_training_review.py and scripts/v5_padding_check.py. The latter requires the previous alternate replay rows. The training checks require local C: and D: audio packs. Keep the [noise and speed benchmark](V5_NOISE_SPEED_BENCHMARK.md) as a separate evaluation before any release.
