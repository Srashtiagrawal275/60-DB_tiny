# Noise-only pilot · 22 December 2026

[Validation](../reports/phase1/noise_v1.json) · [Local listening preview](../hf_access_test/noise_v1/preview/index.html) · [Private pack](../hf_access_test/noise_v1/)

Prepared separately from the submitted clean job. Same 7,200 IDs, groups, references, offsets, lengths and order. 6,480 unchanged waveforms. Each 50-update stage contains 80 mixed clips per language. Across three stages each language has 80 at each of 15, 20 and 25 dB. Exactly 720 clips (1.244 hours) differ. No speed, telephone filter, reverberation or masking applied.

## Sources and reuse

David Snyder, Guoguo Chen and Daniel Povey, [MUSAN, a Music, Speech, and Noise Corpus](https://www.openslr.org/17/), 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Parquet mirror](https://huggingface.co/datasets/corypaik/musan/tree/76f9882cfa4475efe11508ac9aa32722f84ca5b7). Retain attribution, provenance and modification notes. Only noise/free-sound files covered by the [supplied notice](https://huggingface.co/datasets/corypaik/musan/blob/76f9882cfa4475efe11508ac9aa32722f84ca5b7/licenses/noise/free-sound/LICENSE) were eligible. No Sound Bible, music, or speech subsets used. These terms cover the noise source only. Keep the speech pack private.

Use both noise/train-0000{0,1}-of-00002.parquet files and the FreeSound LICENSE in hf_access_test/noise_v1/musan. Source hashes pinned in scripts/v5_noise_library.py. Run that script with system Python, then scripts/v5_noise_screen.py with .venv310gpu and the isolated faster-whisper audit dependencies. Run scripts/v5_noise_mix.py with system Python, scripts/v5_noise_verify.py with .venv310gpu and scripts/v5_noise_preview.py with system Python.

## Controls and limitations

The source inventory checked exact PCM hashes against both DEMAND evaluation files. Silero VAD at 0.35 with 100 ms minimum speech excluded 170 whole recordings from 843 unique inputs. A VAD pass is not a guarantee of speech-free noise. 406 distinct backgrounds were selected with no overlapping segments and at most three uses. MUSAN file names do not establish semantic environment coverage. Real competing speech, household, traffic, marketplace and device coverage need separate listening and independent phone tests.

Selection uses duration strata within each language and five-update block. Noise is mean-centered and scaled by whole-clip RMS relative to the original, including any existing background and pauses. Common gain limits peaks to 32000. The reported SNR measures added noise only. All stored waveforms were reconstructed and checked. The largest 16-bit SNR deviation was 0.00648 dB. No training accuracy is implied.

Before a Kaggle comparison, review the preview, stage the separate pack with its own hashes and checkpoint namespace, and start from the identical 36,200 initialization and training schedule. Never concatenate with the clean pilot or use the clean checkpoint as the noise arm starting point. Compare matched steps on clean, traffic, cafeteria, speed and streaming final words per language. Keep the prior combined augmentation stopped.
