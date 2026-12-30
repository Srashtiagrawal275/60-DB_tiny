# V5 language error audit and release checklist

22 December 2026 · V5 average 36,200 / 36,450 · Greedy decoding

**Long-term target — strictly below 10% WER for each of English, Hinglish and Hindi.** This supersedes the earlier 15–20% proposals. Track CER independently. Report original, noisy, naturally fast and combined conditions separately. Do not use development scores to claim production readiness.

**Update** — [Padding correction, updated FP32 language scores and DEMAND results](V5_FOLLOWUP_CHECKS.md). The tables below preserve the historical baseline.

## Verified baseline

The [audit](../scripts/audit_v5_languages.py) verified the checkpoint hash, checked saved predictions against average_dev.json and reproduced every stored word substitution, deletion, insertion and character edit count. No new inference or training was needed. The earlier 300-clip noise panel is a subset. Differences between these panel scores do not measure model improvement.

| Panel | Clips / groups | Words | WER %, 95% interval | CER %, 95% interval | S / D / I | Fewer edits needed for <10% here |
|---|---:|---:|---:|---:|---:|---:|
| Indian English | 473 / 54 | 5,499 | 31.57 (27.55–35.56) | 14.96 (12.77–17.19) | 1,325 / 226 / 185 | 1,187 |
| Hinglish | 550 / 161 | 10,171 | 30.53 (28.24–32.94) | 16.76 (15.18–18.43) | 2,482 / 395 / 228 | 2,088 |
| Hindi | 691 / 202 | 8,681 | 25.41 (23.74–27.07) | 11.08 (10.08–12.11) | 1,832 / 246 / 128 | 1,338 |
| Additional English, Common Voice | 64 / 47 | 637 | 55.10 (49.35–61.03) | 22.25 (18.23–26.86) | 287 / 25 / 39 | 288 |

WER counts substitutions, deletions and insertions divided by reference words. CER counts Unicode code points including spaces and combining marks. Intervals use 5,000 bootstrap resamples by speaker group. English and Hinglish WER intervals overlap. Keep the extra English source separate given its size, different domain and the [historical speaker screening caveat](MODEL2_V5_AVERAGED_CHECKPOINT_QUALIFICATION.md). Local audio measurements cover the 1,714 primary clips only.

## Findings

**English.** Substitutions account for 1,325 of 1,736 edits. Common omissions include the (24), a (21) and there (11). Character substitutions include e → a (55) and a → e (52). There were 205 space deletions and 135 space insertions. Of 203 reference tokens appearing fewer than ten times in the normalized training manifest, 187 were substituted or deleted. Yet 971 misses came from 4,624 occurrences of frequent words seen at least 100 times. Expanding vocabulary alone leaves many errors. Of 1,325 substituted words, 102 changed to Devanagari.

**Hinglish.** Highest CER. Latin-script tokens had 804 misses out of 1,779 (45.19%) compared with 2,071 of 8,390 Devanagari tokens (24.68%). Among Latin substitutions, 345 changed to Devanagari. Tokens adjacent to a script change had 32.19% misses versus 25.78% elsewhere. Inspect legitimate transliteration separately from wrong words. The 57 color → colour substitutions reflect an explicit [training spelling rule](../scripts/m2_cleanup_proposal.py).

**Hindi and Hinglish.** The model produced हैं once against 659 reference instances, with 386 Hindi and 205 Hinglish direct substitutions to है. The original parent produced zero instances. The filtered training manifest contains 31,061 हैं and the pilot contains 1,917. Both forms are supported by the tokenizer. Hindi character alignment shows 489 deletions of the nasal mark ं. Other substitutions include यहां → यहाँ (78 Hindi, 46 Hinglish) and बहोत → बहुत (47 Hindi, 27 Hinglish). A blanket replacement could corrupt 1,643 correctly aligned है tokens. Examine audio, annotation consistency and decoder scores before assigning a cause. This differs from the corrected browser finalization bug because these are Python predictions.

**Scoring sensitivity.** Prior reference-normalized WERs were 31.50%, 29.29% and 24.34% for English, Hinglish and Hindi. Normalization explains only part of the gap. Token miss rates count substitutions and deletions, excluding insertions. Frequency compares exact reference spelling against normalized training targets. Variants may look unseen. Tied alignments can move an individual error between words.

## Audio and training coverage

| Language | Slowest → fastest quartile WER | Shortest → longest WER | Lowest → highest level contrast WER | Training pool | Pilot |
|---|---:|---:|---:|---:|---:|
| English | 34.92 → 31.68 | 26.39 → 37.52 | 37.58 → 27.59 | 71,933 clips / 122.85 h | 4,000 |
| Hinglish | 29.68 → 30.07 | 28.40 → 31.63 | 29.98 → 32.29 | 36,689 / 67.94 h | 4,000 |
| Hindi | 23.83 → 25.80 | 25.47 → 27.09 | 28.11 → 24.34 | 72,898 / 124.05 h | 4,000 |

Contrast is the gap between the 95th and 10th percentile energy levels in 20 ms frames. It depends on silence, gain and background and cannot identify actual SNR. All 473 English clips touch full scale at least once. Inspect normalization and sustained saturation before attributing errors to clipping. Duration, speaker and source are confounded. Natural speed quartiles show no consistent trend.

No empty normalized targets or unsupported code points were found in 181,520 training rows. The top ten Hindi group IDs represent 33.12% of Hindi hours, which warrants checking group definitions. English has 4,889 repeated normalized text rows beyond first occurrences. Repeated phrases may represent distinct recordings. Of 4,000 pilot examples per language, 2,880 English clips came from CV21, 3,670 Hinglish clips from MUCS and 2,092 Hindi clips from Kathbath. The pilot sampled only 5.5–6 second clips. Test source and duration diversity before increasing English sampling. Available data differs from lifetime model exposure.

## Step-by-step checklist

- [x] Verify browser finalization against Python on 300 clips. Preserve corrected export and rollback weights.
- [x] Establish language WER, CER, confusion, duration, audio and training coverage baselines. Keep the [300-clip noise benchmark](V5_NOISE_SPEED_BENCHMARK.md) of 31.60% original, 51.28% noisy, 34.56% faster and 54.46% combined.
- [x] [Verify the hai/hain contrast](V5_HAIN_INVESTIGATION.md) and [review IndicVoices-R suitability](V5_INDICVOICES_R_REVIEW.md). Recording-level overlap remains unresolved.
- [x] Isolate padding sensitivity and validate the Python evaluation fix on 42 diagnostic and 300 mixed-duration recordings.
- [x] Score traffic and cafeteria mixes and background-only clips. Reserve both recordings for evaluation.
- [x] Prepare [phone protocol and listening packets](V5_PHONE_CHECKS.md).
- [ ] Review [36 primary failures plus 12 extra English cases](../reports/v5_language_audit/review.csv) with native listeners. Include matched correct examples and targeted है / हैं pairs. Check labels, endpoints, competing speakers, transliteration and timing. The additional English FLAC files were located on D: during the subsequent replay. Keep evaluation clips out of training.
- [x] [Compare matched decoding limits, CTC scoring, padding and pilot audio identity](V5_DECODER_AND_AUDIO_AUDIT.md) on local data.
- [ ] Complete the [24-clip training listening review](../reports/v5_decoder_audit/training_review.html), and check decoding on independent phone audio before changing defaults.
- [ ] Assemble a locked phone test set with independent speakers, matched normal and fast prompts, quiet and noisy environments, spontaneous code switching and different devices. Record consent and licenses.
- [ ] Verify licenses and attribution for real noise sources, hold out unseen environments and compare raw versus processed phone capture. Establish WER and CER per language at several SNRs, plus false words during noise-only audio.
- [ ] Compare matched continuation, source-balanced accuracy training, noise-only and combined pilots. Isolate speed separately. Use a verified trainable parent, 250 updates per screening arm and validation every 50. Repeat promising arms with a second seed. Protect original scores by language and monitor latency.
- [ ] Extend training only after repeatable improvements. Re-export, rerun browser parity and verify on phones. Require below 10% WER per language on the agreed independent release benchmark. Publish evaluation protocol, normalization and licensing details with the open-source release.

## Results

Run .venv310gpu/Scripts/python.exe scripts/audit_v5_languages.py from the repository root. [All slices](../reports/v5_language_audit/slices.csv) · [Word counts](../reports/v5_language_audit/words.csv) · [Confusions](../reports/v5_language_audit/confusions.csv) · [Token patterns](../reports/v5_language_audit/patterns.csv) · [Training sources](../reports/v5_language_audit/training.csv) · [Diversity](../reports/v5_language_audit/diversity.csv) · [Form counts and intervals](../reports/v5_language_audit/forms_and_intervals.csv) · [Clip measurements](../reports/v5_language_audit/clips.csv)
