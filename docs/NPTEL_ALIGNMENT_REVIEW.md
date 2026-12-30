# NPTEL English alignment review

The screened subset contains 11,781 clips from 538 videos and 47 courses, totaling 25.61 hours. Re-decoding the six original shards and applying the original PCM conversion produced identical samples for every clip. Raw transcript words matched source words after case and punctuation normalization. Of 11,750 clips with a following row in the same video and shard, zero timing windows overlapped. Two audio durations differed from metadata by 211 and 239 ms. The original unsegmented lectures were not available for a direct check.

Whisper Small through faster-whisper independently transcribed listener clips 4, 7 and 10. It omitted the disputed openings in all three. Clip 4 also lost “path” in Whisper. The extra ending heard by Whisper on clip 10 did not match the start of the next transcript. Keep all three for review without automatic correction.

The separate seeded random sample of 200 excluded those three. After lowercasing and tokenization, flag an apparent shift of one to four words when three consecutive words then match at the start or end. This misses some errors and can flag valid speech, especially filler words or repeated phrases. Whisper flagged 75 clips, including 41 with omitted openings and 29 with omitted endings. Categories overlap. The existing CTC transcript flagged nine, with seven matching Whisper on direction, boundary and shift size. These counts measure recognizer disagreement, not human-confirmed label errors.

Across the full subset, 69 clips showed matching shifts in CTC and supplied source predictions. The [private queue](../hf_access_test/nptel_check/review_queue.json) combines those with duration discrepancies, human flags and random Whisper flags, totaling 148 clips (0.349 hours). Prioritize the three human reports and seven matching random cases for word-level alignment before changing labels. Preserve the remaining data. No training inputs were modified.

[Counts](../reports/phase1/nptel_alignment.json) · [Whisper transcripts](../hf_access_test/nptel_check/second.jsonl) · [Detection rules](../scripts/nptel_results.py)
