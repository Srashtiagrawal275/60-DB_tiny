# V5 decision brief for 5 pm IST · 22 December 2026

## Decision

Recommend a bounded, unaugmented continuation first. Keep the current averaged checkpoint as the benchmark. The initial local attempt stopped after four updates without saving weights. The private Kaggle pilot starts afresh at 36,200. No checkpoint has been promoted or source manifest replaced. No restored IndicVoices-R data is included. Plain source audio can still contain background noise.

## Data now staged locally

[Private folder](../hf_access_test/finetune_v1/) · [Hashes and counts](../reports/phase1/prepared_v1.json) · [Selection](../reports/phase1/pilot_dry_run.json) · [GPU preflight](../reports/phase1/pilot_preflight.json)

- pilot.pcm and pilot.jsonl form a self-contained 16 kHz mono signed 16-bit pack. 7,200 unique clips, 12.411 h, 5,085 group keys, at most ten per group. All prior pilot IDs and the 72-clip review panel excluded. Existing V4 exposure remains possible. Language, source, duration and ending targets are design choices for testing.
- English uses 960 Vaani, 600 Common Voice 21, 600 NISP and 240 Common Voice 27. Hinglish uses 1,440 Vaani and 960 MUCS. Hindi uses 1,200 Vaani, 480 Kathbath, 360 NISP and 360 Common Voice 27. No original or restored IndicVoices in this pilot.
- full.jsonl references existing local PCM on C and D. English 69,777, Hinglish 36,143 and Hindi 71,055. The 309.16 h candidate preserves 15,938 original IndicVoices records already in V5. It includes the pilot. Never concatenate these two manifests. Full-data continuation needs its own sampler, device budget and resume test. No full-run job is enabled.
- review.jsonl keeps 4,545 rows aside. Historical CTC disagreement at least 50%, missing scores, transcript length flags, script predictions, exact duplicate flags, CTC infeasibility, mixed-script Hindi or suspicious panel membership triggered review. These are not confirmed label errors. This filtering can remove useful hard speech. Audit the held pool before scaling.
- [Rate pairs](../reports/phase1/rate_pairs.json) identify 120 replacements per language for a separate comparison only. Different speakers and text from the same source, matched duration and final है/हैं category. This changes content as well as rate. Keep the first pilot unchanged. Natural speaking rate is approximated by transcript words per second.

## Diagnostic evidence and actions

- [Archived decoder comparison](../reports/v5_decoder_audit/summary.csv) and [timings](../reports/phase1/decoder_and_mix.json). On 100 recordings per language, beam 4 reduced English WER from 38.05 to 36.23 and Hindi from 28.00 to 26.85. Hinglish changed from 29.52 to 29.46. Median CPU decoding rose from 38–44 ms to 169–183 ms excluding the encoder. Test reranking finalized segments separately and retain greedy interim output. No browser or mobile latency claim.
- [Endpoint review](../reports/phase1/ending_check.json). The final 30 ms energy flag appears in 711 Hinglish pilot clips, including 493 MUCS. On the small archived replay, 10/18 flagged Hinglish last words matched versus 71/82 others. This association does not prove clipping. Use the [32-item local panel](../hf_access_test/finetune_v1/endings.html) before changing any labels. The [earlier 72-item panel](../hf_access_test/v5_verify/listen.html) also awaits independent listeners.
- [Audio checks](../reports/phase1/candidate_audio_flags.json). No pilot clip has over 1% samples above 0.999 absolute amplitude. Two English clips have estimated SNR below 15 dB. Two Hindi clips in the full candidate exceed the 1% rail flag. Inspect before full training.
- English has 77/2,400 pilot clips at 3.5 words/s or faster. [Prior speed analysis](../reports/v5_language_audit/slices.csv) shows more deletions in the highest natural-rate quartile for each language. Keep clean, speed-only, independent noise-only and combined tests separate. DEMAND stays evaluation-only.
- Track script substitutions, insertions, deletions, missed and falsely emitted हैं and terminal word accuracy in addition to strict WER and CER. Do not replace है globally. Keep spelling normalization as a sensitivity check only.

## Bounded run after approval

Local execution is restricted to validation. Use Kaggle for all training and fine-tuning. The first private GPU job is limited to 50 steps. At each step it accumulates 12 microbatches of four clips, 16 examples per language. Materialized duration groups span 1–15 seconds. This is a different batching regime from the earlier two-T4 pilot. Run from repository root with .venv310gpu. Default preflight verifies all 1,800 microbatches and their audio digests, full index ranges, tokenizer round trips and three full audio reads. It restores the checkpoint and probes four batches plus one scaled accumulation. Optimizer stepping and a fresh-process post-update resume remain untested.

[Kaggle clean pilot](https://www.kaggle.com/code/srashtiagrawal0810/stt60db-v5-clean50) runs the first 50 updates. Verify Kaggle completion, output hash and checkpoint state before local evaluation with python scripts/v5_candidate_eval.py 50 and python scripts/v5_candidate_compare.py 50. No automatic continuation. Later stages need separate Kaggle resume jobs. Do not run the original two-T4 job with this pack.

Require comparison with both update 36,200 and the current averaged model. Stop on nonfinite gradients or reproducible regressions. Check paired speaker intervals, source-specific English, all three languages, final words, noise, speed, latency and actual phone capture. Repeated development results do not count as release evidence. Before a full run validate noise licensing, split and fingerprint checks on the final inputs, normalization, actual batch memory, restart and throughput. The independent release target is WER below 10% in each language. Report CER separately.

## Fresh FP32 comparison

[Update 36,200 with context migration](../reports/phase1/candidate_base.json) · [Current average](../reports/phase1/candidate_avg.json) · [Paired differences](../reports/phase1/paired_delta_avg.json). Same padding-safe decoder and inputs for both. WER difference intervals use 5,000 paired speaker-group resamples. They measure development uncertainty only.

| Panel | Clips | Base WER / CER | Average WER / CER | Average minus base WER, 95% interval in points |
|---|---:|---:|---:|---:|
| Vaani English | 473 | 35.82 / 17.72 | 31.48 / 14.97 | −5.47 to −3.25 |
| Vaani Hinglish | 550 | 33.48 / 19.37 | 30.51 / 16.77 | −3.65 to −2.29 |
| Vaani Hindi | 691 | 29.11 / 13.29 | 25.43 / 11.07 | −4.39 to −3.02 |
| Supplementary English | 64 | 59.97 / 25.37 | 55.10 / 22.25 | −8.70 to −1.48 |

The average reduced total word edits but increased insertions in each primary language. Neither checkpoint recovered any of the 659 reference हैं tokens. The average produced है for 594 of them. The 557 Hinglish cross-script substitutions and 208 lost nasal markers are distinct diagnostic targets. The English supplementary panel warrants a separate regression check. Improvements against 36,200 alone do not justify replacing the average.

## Human listening validation

The [original review](MODEL2_V5_HUMAN_LISTENING_VALIDATION.md) covers an earlier cleanup proposal. Exactly one of 204 clips had a logged decision on inspection. The reviewer marked 042 as needing correction with minor transcript and script issues. They marked both ends intact, contrary to the automated suspicion. It is absent from the pilot and full index. Six original panel clips occur in the pilot and 161 in the full index, all pending. Separate prompted reference confirmation does not count here.

[Private pilot review](../hf_access_test/finetune_v1/human/index.html) ? [Coverage](../reports/phase1/human_status.json). Two independent bilingual reviewers should use separate codes. Play to the end, type the speech, mark the ending, reveal the reference, choose a decision and export the JSON. Compare the two local exports with python scripts/v5_human.py --compare first.json second.json. Keep them private. Disagreements, uncertain endings and transcript differences require adjudication. No automatic relabeling. The targeted sample cannot estimate population accuracy. Only simulated UI events were tested. No human response is inferred.
