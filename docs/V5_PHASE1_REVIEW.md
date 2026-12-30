# V5 pre-training review · 22 December 2026

Full training is on hold. No weights or training manifests changed.

## Phase 1

The V5 normalized-target audit reproduced the saved [report](../reports/v5_r1_data.json) including the manifest hash, held-out ID, group and transcript exclusions and tokenizer round trips. Across 181,520 entries (314.83 h) there were no repeated pack, offset and length tuples. This does not detect re-encoded audio. Of 135 CTC-infeasible examples, 105 had too many tokens and 30 needed more frames for repetitions. Preserve the CTC mask in src/training/v5_r1.py and review these clips before changing eligibility.

[Exact word exposure](../reports/phase1/exposure.json) uses archived averaged predictions on Vaani and counts normalized training tokens across languages. These are substitutions plus deletions only. The archived predictions predate the padding fix. The pool represents available examples, not a history of all training exposures.

| Language | Errors on words absent from pool | Errors on words occurring at least 100 times | Total substitutions and deletions |
|---|---:|---:|---:|
| English | 52 | 971 | 1551 |
| Hinglish | 262 | 1904 | 2877 |
| Hindi | 189 | 1366 | 2078 |

Prioritize independent listening on frequent confusions and word endings. Audit mixed-script spelling separately. No automatic relabeling. The [decoder panel](../reports/v5_decoder_audit/summary.csv) supports testing beam 4 on independent speakers with mobile latency measured. Hinglish improved by only one word edit on this panel.

IndicVoices-R access still returned 403 on a Hindi shard. Keep it excluded pending source recording, speaker, transcript and audio overlap review across train and held-out splits. Preserve test data. A [local alternative](../reports/v5_language_audit/indicvoices_inventory.json) has 7748 clips outside known groups, only 33 meeting prior signal thresholds.

## Remaining checks in order

1. Complete listener checks and source licensing review. Verify final PCM integrity and train/dev/test audio fingerprints across sources. Freeze splits, sampler weights, normalized labels, tokenizer and baseline checkpoint hashes.
2. Obtain independent licensed training backgrounds. Exclude DEMAND evaluation recordings and related channels. Compare same-seed clean and mild noise-only pilots on identical speech and update budgets. Log achieved SNR, clipping, memory, throughput, loss and clean/noisy WER and CER by language. Reject regressions and investigate confidence intervals before scaling.
3. Evaluate speed and telephone effects separately and jointly. [Replay metrics](../reports/phase1/conditions.csv) use the 300-clip ONNX panel, 100 per language. Fast means FFmpeg atempo 1.25. Both means fast plus synthetic white noise at 10 dB. Complete [physical phone testing](V5_PHONE_CHECKS.md) including final words and silence.
4. Before full training rerun the entire audit on the exact proposed inputs, verify resume and a bounded dry run, and review comparisons for all three languages. Release requires WER below 10% separately per language on independent data. Report CER separately. No accuracy guarantee follows from preparation alone.

Reproduce exposure with scripts/v5_phase1_exposure.py. Run hf_model2/audit_speed_cer.py then scripts/v5_phase1_conditions.py for paired results. The latter checks the earlier word counts and DEMAND baseline before aggregating.

Update 22 December 2026. [Hindi access and overlap results](V5_INDICVOICES_R_REVIEW.md) supersede the 403 above. Candidates remain excluded pending review.

## Expanded archive screen and full-data decision

Keep all IV-R material outside the training manifest. The prior 5,177 candidates excluded V4, V5 and configured holdouts. This second pass also screens locally stored originals, including unused audio. Shared speaker ID is a conservative quarantine rule, not evidence of identical speech.

The [expanded screen](../reports/phase1/ivr_strict.json) checked 86 JSONL files on both packed drives, the V5 manifest and Vaani development data, plus 86,963 original chunk keys. Counts include repeated historical manifest rows. There were 17 direct chunk hits, 4,977 shared archive speaker IDs, 9 matching archive texts and 4 rows with repeated candidate texts. These categories overlap. The 200 remaining clips are all extempore Hindi, 0.543 h from four speakers. In 153 the simplified normalized and verbatim text hashes differ. No label is automatically preferred. Cross-corpus speaker aliases and text variants remain unresolved.

Before considering inclusion, finish audio checks on every candidate and every evaluation source, check speaker aliases, review labels with independent Hindi listeners, and repeat on the final combined manifests. Keep IV-R test out. Current decision adds zero clips. Do not infer any improvement from this screening.

Continue Phase 1 in English, Hinglish and Hindi with matched listening controls, correction adjudication and decoder comparisons. Then run independent noise-only, speed and phone pilots against a clean control. Measure WER and CER per language, final-word accuracy, latency and memory. Before full training, freeze exact dataset hashes and speaker splits, check licensing, channel conversion, clipping, sampling balance, CTC masking, throughput and checkpoint resume. Keep the previous heavy augmentation run stopped. Evaluate the below-10% WER release goal independently per language.

## Private Kaggle audio screen

The [private CPU run](https://www.kaggle.com/code/srashtiagrawal0810/stt60db-ivr-audit) processed all 200 review rows from 22 pinned train shards. Its temporary audio was not exported. All decoded as 48 kHz stereo. Mean downmix and polyphase resampling to 16 kHz produced no peaks above one. [Internal screen](../reports/phase1/ivr_internal.json) and [external screen](../reports/phase1/ivr_screen_full.json).

Compared 20 ms log-energy sequences at zero lag with duration differences up to 100 ms against V4, V5, original packed IndicVoices training data, configured evaluation sets and Vaani development audio. Of 289,065 indexed locations, 245,290 met the duration filter for at least one candidate. There were 675,111 comparisons. Fourteen candidates reached the exploratory listening priority cutoff of 0.70, four above 0.90, maximum 0.949. These are short clips and similar pauses can inflate scores. One of 280 similar-duration internal pairs reached 0.806. Both members were already flagged externally. The private listening_priority.json contains the 14 candidate references.

No duplicate verdict follows from a correlation alone. Keep all 200 quarantined. Resolve high scores with direct waveform and spectral matching plus listening. Check shifted and trimmed material before any inclusion. Do not expand a 33-minute, four-speaker source at the expense of higher-priority English and Hinglish work.

Reproduce with scripts/ivr_strict.py, the pinned Kaggle build, scripts/ivr_screen.py --full and scripts/ivr_internal.py. The full screen supersedes the first 16-clip sample.

[Current V5 transcript verification and training decision](V5_TRANSCRIPT_VERIFICATION.md)
