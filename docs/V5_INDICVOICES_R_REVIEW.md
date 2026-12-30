# IndicVoices-R fit review for Model 2 V5

## Decision

Consider a small Hindi evaluation before adding restored speech to training. Keep the English and mixed-script Hinglish work separate. No IV-R files were downloaded or added. The public [dataset card](https://huggingface.co/datasets/ai4bharat/indicvoices_r) lists CC BY 4.0, gated access, 48 kHz audio, speaker metadata and verbatim and normalized text. The local Hugging Face account check returned HTTP 403 for the gated files. Public metadata at revision 5f4495c91d500742a58d1be2ab07d77f73c0acf8 lists Hindi train and test shards. No terms were accepted.

## What the source offers

[Table 3 of the IndicVoices-R paper](https://www.proceedings.com/content/079/079017-2176open.pdf#page=5) reports 1,704 hours and 10,496 speakers across 22 languages. Hindi contributes 74.60 hours, 27,557 utterances and 399 speakers. The authors report 70.28 hours of extempore Hindi and 4.31 hours read. Published subtotals are rounded. There is no dedicated English or Hinglish row. These are published statistics and may differ from current repository splits.

The collection is derived from IndicVoices for speech synthesis. Restoration, dereverberation, loudness adjustment and speaking-rate filtering may change the cues important for ASR. It offers a test of cleaner Hindi speech and potential original/restored pairs. It cannot establish real-world noise or fast speech performance. No ASR benefit is demonstrated for our checkpoint.

## Local evidence

The [inventory script](../scripts/audit_indicvoices_inventory.py) joined the quality index, packed training metadata, V4, V5 and v1_val using IDs and group keys. [Counts](../reports/v5_language_audit/indicvoices_inventory.json) are for original IndicVoices only.

- The quality index covers 74,454 clips, 131.91 hours and 2,041 groups. V5 lists 17,066 clips, 33.56 hours and 1,558 groups, all those clip IDs also in V4. V5 has 9,150 conversational, 7,139 extempore and 777 read clips from this source. The normalized text has 7,414 occurrences of हैं and zero clips with lowercase Latin letters. Script alone cannot determine the spoken language.
- Of 57,351 clips outside those V4 and V5 lists, 7,748 clips or 16.95 hours come from 482 groups absent from the checked training and v1_val lists. Only 33 of these met the previous signal and duration thresholds before any speaker cap. See the [original quality audit](INDICVOICES_HINDI_AUDIT.md). These are not verified new speakers across all historical datasets.

## If file access becomes available

1. Pin the revision, attribution and provenance. Inventory Hindi training metadata first. Keep test files separate. Map original IDs and speaker aliases, then compare time boundaries, normalized text and acoustic fingerprints. Raw byte hashes alone miss restored duplicates.
2. Report unique hours and speakers, paired restorations, unresolved matches and all validation exclusions. Keep both versions of a recording in the same split. Never promote held-out audio to training.
3. Audit a small stratified sample with bilingual listeners. Compare verbatim and normalized labels, है versus हैं, nasal vowels, truncated words, restoration artifacts and script changes. Resample copies to mono 16 kHz and preserve originals.
4. Compare original-only and restored replacements on matched utterances with equal training budgets. Test new non-overlapping material separately. Evaluate independent phone speech, clean and noisy WER/CER, natural speed, and both false positives and misses for हैं. Preserve English and Hinglish accuracy. Do not scale on the strength of a TTS quality score.
## Update · Hindi metadata access restored, 22 December 2026

This supersedes the access status above and in V5_PHASE1_REVIEW.md. All 99 train and two test shards were read at the [pinned AI4Bharat revision](https://huggingface.co/datasets/ai4bharat/indicvoices_r/tree/5f4495c91d500742a58d1be2ab07d77f73c0acf8/Hindi). Metadata only except the previously downloaded first test shard. [Aggregate counts](../reports/phase1/ivr_overlap.json) use the duration column. Current split sizes differ from the paper.

| Split | Clips | Hours | Speakers | Same chunk as V5 | Same speaker as V5, clips |
|---|---:|---:|---:|---:|---:|
| Train | 26318 | 71.835 | 368 | 737 | 19585 |
| Test | 376 | 0.917 | 16 | 14 | 273 |

Compared original basename and chunk after removing the enhanced suffix across 86,963 local source rows. All 3,960 train chunk matches agreed in duration within 100 ms. Of those, 3,919 matched speaker and a transcript variant too. There were 23 train chunk matches and 676 speaker-level clip matches with held-out data. Categories overlap. Avoid the full IV-R test split for independent model claims.

On the first test shard, all 12 matching V5 pairs had peak 20 ms log-energy envelope correlation at zero lag within the searched window. Zero-lag median was 0.994 versus 0.071 across 132 mismatched comparisons. Downmixed 48 kHz stereo to mono for this comparison. This supports those matches only.

The local review_only.jsonl excludes repeated IV-R train chunk keys and any matching chunk, IndicVoices speaker ID or simplified transcript hash against V4, V5, configured evaluation sets, Vaani dev and IV-R test. This conservative check leaves 5,177 clips (14.106 h, 89 speakers). Speaker aliases and near duplicates remain possible. There are 17,670 train rows with differing simplified normalized and verbatim hashes. Differences alone do not establish label errors.

Keep candidates out of training pending sampled bilingual listening, exact pipeline normalization, audio fingerprints, license and attribution review, and clean/noisy comparisons. Verify channel layout and resample to mono 16 kHz before feature extraction. Keep noise training sources independent. Follow the remaining gates in V5_PHASE1_REVIEW.md.

Run scripts/ivr_metadata.py, scripts/ivr_overlap.py and scripts/ivr_envelopes.py in order with system Python and local original packs. The metadata cache and shortlist stay local.
