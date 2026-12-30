# V5 phone streaming investigation and experiment plan

22 December 2026 · Local averaged updates 36,200 and 36,450 · Proposed experiments only

## Evidence

Replayed nine selected development WAVs in hf_model2/examples.json through the CPU V5Stream adapter. Three per language, 96 reference words total. All nine original outputs matched the saved hypotheses after splitting whitespace. Each cell below counts word edits against the same references. Insertions can bring errors above the word count.

| Tempo | Added noise | English /25 | Hindi /38 | Hinglish /33 | Overall WER |
|---|---|---:|---:|---:|---:|
| Original | None | 3 | 6 | 4 | 13.5% |
| Original | 15 dB | 9 | 19 | 6 | 35.4% |
| Original | 5 dB | 19 | 16 | 12 | 49.0% |
| 1.25x | None | 1 | 5 | 5 | 11.5% |
| 1.25x | 15 dB | 10 | 13 | 8 | 32.3% |
| 1.25x | 5 dB | 26 | 17 | 12 | 57.3% |

The probe uses FFmpeg atempo, then Gaussian noise at nominal whole-clip RMS SNR with seed 42, then peak limiting by uniform scaling. Lower SNR means louder noise relative to speech. These are selected examples and repeated transformations of the same audio. Hindi-02 contributes 13 of 19 Hindi errors at 15 dB. Avoid ranking languages or estimating production WER. Natural fast speech can shorten or merge sounds differently from digital acceleration. The probe bypasses browser capture, ONNX and phone hardware.

Reproduce from the repository root in PowerShell with FFmpeg on PATH.

~~~powershell
$env:PYTHONPATH='.venv310gpu\live_deps;.'
.venv310gpu\Scripts\python.exe reports/v5_noise/demo_probe.py
~~~

[Results](../reports/v5_noise/demo_probe.csv) · [Probe](../reports/v5_noise/demo_probe.py)

## 1. Isolate capture and runtime failures first

- Freeze the deployed model, tokenizer, normalization and browser build hashes. Verify the hosted files against local assets. Keep the current version available for rollback.
- With consent, save local 16 kHz microphone PCM and manually verified references for failed and successful utterances. Record intended and actual input, browser audio settings, clipping, level, missing samples, queue delay and end-of-speech timing. Keep evaluation recordings out of training.
- Replay identical PCM through browser streaming, browser file input, Python streaming and offline inference. Vary chunk boundaries and final silence. Compare final tokens, first differing time, partial text and final words. The [300-clip CPU parity result](MODEL2_V5_STREAMING_PARITY_FIX_REPORT.md) covers only the Python path.
- If only live results fail, inspect dropped audio, resampling, stop/flush and backlog. If ONNX alone differs, compare features, cached states and decoder steps. If all fail on clear speech, inspect reference spelling, code switches, alignment and acoustic errors. If playback itself is hard to understand, prioritize capture.
- Compare the current raw request with device defaults and suppression alone, then gain control separately. Check actual track settings. Use fixed playback distance and volume, repeat across built-in and headset microphones. Test echo cancellation during speaker playback. Compare the selected Realtek device with OS default on desktop. Retain a setting only if paired results improve without losing quiet consonants.

## 2. Build a test set before tuning

Start with 10 speakers per language group, 10 prompts per speaker at natural and naturally fast rates, yielding 600 recordings. Include spontaneous replies, numbers, names and within-sentence switches. Measure actual words and characters per second within each language. Collect slow controls on a subset. Separate development and locked test speakers, rooms and noise sources. Expand if speaker-level uncertainty is wide.

Mix matched copies with unseen fan, road, cafe and competing speech at 20, 10 and 5 dB active-speech SNR. Test room reflections and noise-only segments separately. Define the foreground speaker in advance. Confirm with real recordings in quiet rooms, streets and cafes on budget Android, midrange Android and iPhone, near and at arm's length. Include sustained sessions up to the current 60-second limit. Verify who spoke each reference and keep a consistent Hindi/English script policy.

Report pooled and per-language WER, character error rate, insertions, deletions, substitutions, missed final words, false words per silent/noise minute, first partial and final latency, real-time factor, memory and queue growth. Compare paired differences with speaker-level bootstrap intervals. Inspect fast-speech deletions and how often the five-token decoder limit is reached before changing decoding.

## 3. Run controlled training pilots

Audit the original training loader, augmentation logs, speed distribution and references first. Use a verified trainable checkpoint and its matching optimizer state, since the deployed average is inference-only. Score the starting checkpoint and deployed average separately. Keep architecture, tokenizer, speaker mix, update budget and evaluation fixed.

Run four matched 250-update screening pilots with the same data order and seed. Compare unchanged training, noise alone, tempo alone and both. Start with 50% noise mixing at 5–25 dB, weighted toward 10–20 dB, and independently vary tempo on 30% of clips from 0.9–1.2x. This leaves about 35% untouched in the combined arm. Verify no clipping, valid target lengths and unchanged transcripts. Use licensed training-only noise. Add real fast conversational speech if natural-rate errors persist. Test room responses and phone channel effects in a follow-up arm. Never train on the demo or locked test clips.

Check every 50 updates for clean regression and unstable loss. Repeat promising arms with a second seed and extend only if gains persist. Compare the winning model with and without the best capture settings on the same phones. Re-export and repeat browser parity before release.

## 4. Proposed release criteria

Against the current deployed baseline, target at least 20% relative WER reduction at 10 dB and 10% relative reduction on naturally fast speech if a speed deficit is confirmed. Require clean WER regression no greater than one percentage point per language, no material worsening in real noisy or fast-plus-noisy groups, and no increase in noise-only false words. Require sustained real-time factor below 1 on each target phone, no dropped samples or growing backlog and p95 finalization within 10% of baseline. If intervals are inconclusive, collect more independent speakers before release. Keep the current model if gains occur only on synthetic noise.
