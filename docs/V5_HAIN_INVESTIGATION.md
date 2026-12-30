# Hindi है and हैं investigation

22 December 2026 · V5 averaged checkpoint · Local evaluation only

## Verified result

The [replay](../scripts/replay_hain.py) used the saved checkpoint and tokenizer with verified digests, 16 kHz evaluation audio, original 90-second duration-based GPU batches and greedy RNN-T decoding with up to five symbols per frame. All 1,218 transcripts containing either form in their **reference** matched the saved predictions after outer whitespace trimming. Among those, 504 clips contained at least one हैं. All 2,422 target positions were accounted for. The stored transcripts are the scoring standard. No listening judgment has been made.

| Reference | Occurrences | Correct | Other form | Other word | Deleted |
|---|---:|---:|---:|---:|---:|
| हैं in Hindi | 419 | 0 | 386 | 21 | 12 |
| हैं in Hinglish | 240 | 1 | 205 | 18 | 16 |
| है across both | 1,763 | 1,643 | 0 | 67 | 53 |

The direct हैं → है confusion occurred 381 times on the last reference word and 210 times elsewhere. It appears in Python independently of browser finalization. Alignments use the existing Levenshtein tie ordering. Individual substitutions can depend on tie breaking.

## Evidence about causes

- The filtered manifest had 31,053 exact occurrences of हैं before normalization. All survived. Eight हैँ spellings mapped to हैं. All 12,000 pilot text targets matched their manifest rows. The 1,917 pilot instances survived tokenization and decoding. The tokenizer maps है to [86,96] and हैं to [86,96,41]. These checks rule out systematic removal by this text path. They do not validate the speech content of training files.
- To compare the two words, hold the waveform and all other words constant. Score each full candidate transcript by summing RNN-T alignment probabilities in log space. Positive score differences favor हैं. For 591 direct substitutions, 551 comparisons using the greedy transcript as context favored है. The other 40 favored हैं, one by only 0.000269 natural-log units. In the reference context the split was 552 versus 39. Across all 659 reference हैं positions, 616 reference-context comparisons favored है. Among the 1,763 है controls, 1,760 favored है. These are observed preferences, not estimates of recovery with beam search. The full sequence score includes a length difference of one token and is not the same objective as capped greedy search.
- The independent forward score calculation agreed with torchaudio RNN-T loss on 50 score batches to maximum absolute difference 0.0000077 or less. In a 50-clip single-example CPU cross-check the two implementations differed by at most 0.000051 on reference-context score differences. This is numerical validation only.
- The auxiliary CTC output matched 283/659 reference हैं positions, including 272 of the 591 direct RNN-T substitutions. It also predicted हैं at 67 reference है positions. CTC is a useful comparison and carries a false-positive risk. These data do not isolate the encoder, decoder, labels or audio as the sole cause.
- An exploratory run grouping 12 similar-duration clips differed from stored output on 21 of 1,100 completed transcripts. Eight of 1,930 aligned target positions changed predicted category and seven changed score preference. This partial check was stopped to free GPU resources. Keep the original batching for comparisons and investigate padding and numerical sensitivity before making cross-runtime claims.

## Decision and next checks

1. [Listen blind to 16 local clips](../reports/v5_hain_replay/listen.html) with two Hindi speakers. Eight Hindi and eight Hinglish clips were selected for contrasting predictions and controls. Keep unclear cases separate. This targeted review is not an accuracy estimate. Do not distribute the embedded evaluation audio.
2. Check the matching training audio separately across sources and inspect pronunciation, truncation and transcription conventions. Test any decoding change on unseen speakers and protect correct है. Avoid global substitutions. Track other nasal marks, clean and noisy WER/CER, insertions and mobile latency.
3. Test matched search limits and CTC-assisted scoring against greedy before training. Compare [IndicVoices-R](V5_INDICVOICES_R_REVIEW.md) only after checking overlap. Keep the [release checklist](V5_LANGUAGE_ERROR_AUDIT.md) and <10% WER per language goal.

[Counts and score summaries](../reports/v5_hain_replay/summary.json) · [Per-position data](../reports/v5_hain_replay/pairs.csv) · [Integrity record](../reports/v5_hain_replay/integrity.json) · [Aggregation](../scripts/summarize_hain.py)

Reproduce from the project root with the local data packs and CUDA environment. Run scripts/replay_hain.py, scripts/summarize_hain.py and scripts/hain_listening_review.py using .venv310gpu/Scripts/python.exe. The supplementary 50-clip and alternate batch comparisons refer to saved partial runs only.
