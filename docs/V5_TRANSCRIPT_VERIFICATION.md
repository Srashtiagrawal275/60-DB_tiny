# V5 suspicious recordings and transcript review · 22 December 2026

Decision for the 4:30–5:00 pm IST review — keep the current checkpoint and manifest unchanged. No IndicVoices-R additions. Existing original IndicVoices is retained. Prioritize controlled continuation tests before committing to full training.

## Verified data integrity

The [read-only PCM scan](../reports/phase1/pcm_integrity.json) found 181,520 unique 16 kHz PCM digests, no flat recordings, conflicting exact duplicates or exact matches against 32,266 distinct held-out PCM digests. All 12,000 pilot hashes matched. This covers configured evaluation sets and archived dev audio. Re-encodes, clipped excerpts and speaker aliases remain possible.

[Historical flags](../reports/phase1/v5_flags.json) include 1,114 English, 509 Hinglish and 1,302 Hindi examples with old model CER at least 50%. High energy in the final frames alone cannot establish truncation. [Current labels](../reports/phase1/final_forms.json) put all 870 historical English-with-Devanagari warnings in Hinglish. All 36,689 Hinglish targets contain both scripts. The 57 mixed-script Hindi targets are from hi_cv27. Review names, acronyms and borrowed words before changing language tags.

## Independent check

[Private listening panel](../hf_access_test/v5_verify/listen.html) · [paired results](../reports/phase1/paired_recognition.json). The panel deliberately selects extreme historical CTC discrepancies with 4+ words and 2–14 seconds, up to six pairs per source and distinct groups. Controls have historical CER at most 15%, same source and language, duration within one second. This selection cannot estimate overall training quality. These are in-training clips. V5 ran one at a time on GPU. The independent CPU model was multilingual faster-whisper-small with English forced for English and Hindi forced for Hindi and Hinglish, no label prompts. Diagnostic CER uses lowercase, punctuation simplification and spaces. Insertions can push CER over 100%.

| Language | V5 flagged / control CER | Whisper flagged / control CER | Both CER ≥50% on flagged clips |
|---|---:|---:|---:|
| English | 75.77 / 7.52 | 41.07 / 5.08 | 3 of 12 |
| Hinglish | 72.30 / 10.66 | 105.81 / 87.38 | 9 of 12 |
| Hindi | 91.21 / 9.32 | 117.99 / 18.65 | 7 of 12 |

Whisper was within 20% CER of 7 flagged English references. For example, clips 1 and 16 were recognized by Whisper in English while V5 emitted Devanagari. Whisper often rendered Hinglish in Devanagari and was unreliable on controls. Do not infer incorrect labels from either model. Two independent bilingual reviewers should transcribe before revealing labels, mark ambiguous or cropped speech and adjudicate disagreements. No human judgments were recorded. No automatic deletions or relabeling.

## Streaming and next experiment

[Archived replay](../reports/phase1/stream_final.json) used 100 clips per language. Final streaming transcripts matched offline in 300/300 versus 282/300 before the earlier fix. These were prerecorded inputs. Physical microphone endpointing remains untested here.

| Language | Final WER | Final CER | Exact last word | Final reference word aligned as deletion |
|---|---:|---:|---:|---:|
| English | 38.05 | 18.58 | 50/100 | 1 |
| Hinglish | 29.52 | 16.85 | 81/100 | 2 |
| Hindi | 28.00 | 12.58 | 52/100 | 2 |

Exact last word compares terminal tokens. Aligned deletion uses minimum-edit alignment. Neither directly measures microphone clipping. Of 60 references ending in हैं, none were exact and 54 ended in है. [Cross-script substitutions](../reports/phase1/script_substitutions.json) represent 35/385 English, 95/399 Hinglish and 16/317 Hindi substitutions in the final replay. These count different scripts, not necessarily phonetic equivalents. Do not globally replace है or suppress a script in mixed speech.

1. Freeze evaluation and leave release speakers untouched. Review flagged audio, the 57 mixed-script Hindi rows and the है/हैं contrast before editing labels. Evaluate beam 4 and CTC rescoring against greedy with streaming latency and final-word errors. Inspect English substitutions and mixed-script alternatives by source.
2. Compare equal-budget clean continuation from the verified checkpoint against one change at a time. First compare reviewed labels or source balancing. Use identical sampling seeds, update counts and periodic evaluation. Require improvement on independent speakers, monitor CER and WER by language and retain the baseline when uncertain.
3. Only then compare independent noise-only mixing with the clean control. Keep DEMAND evaluation audio isolated. Test speed and phone processing separately, then combined. Measure mobile endpoint losses, latency, peak memory, throughput and convergence. No restart of the earlier heavy augmentation experiment.
4. Before any full-data run, repeat digest, split, licensing, tokenizer, CTC mask and resume checks on the exact proposed inputs. Select continuation if improvements generalize. Consider retraining only with evidence of a material pipeline or model limitation that continuation cannot address. The release goal is below 10% WER separately in each language. CER is a separate metric.

Reproduction uses scripts/v5_pcm_integrity.py, v5_verify_panel.py, v5_verify_current.py, v5_verify_second.py, v5_verify_score.py, v5_verify_scripts.py, v5_stream_final_audit.py and v5_final_forms.py. The private panel and isolated recognition dependencies stay under ignored hf_access_test. Use the GPU venv for current and second recognition, system Python for the other checks.
