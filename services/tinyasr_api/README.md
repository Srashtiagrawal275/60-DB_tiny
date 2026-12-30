# TinyASR API

Phase 1 of `tiny-asr-writeup.md`: existing models behind one interface, no training. It runs the released TinyASR
packs on the CPU. Nothing here is the single multi-head model that the writeup plans.

```powershell
.venv310gpu\Scripts\python.exe -m services.tinyasr_api            # http://127.0.0.1:8010, docs at /docs
```

| Endpoint | Does |
|---|---|
| `POST /v1/transcribe` | Whole file to text with word times |
| `WS /v1/stream` | Live audio to partial and final text, voice and turn events |
| `POST /v1/vad` | Speech segments in a file |
| `GET /v1/models` | Every language code, which can be detected, the packs, and what is not available |
| `GET /health` | Status and engine slots in use |

## Files

```powershell
curl.exe -F "file=@call.wav" -F "language=hi" http://127.0.0.1:8010/v1/transcribe
```

Form fields: `file` (WAV, FLAC, OGG, MP3; stereo is mixed to mono), `language` (see below), `beam` (1–8, default 4),
`confidence`, `key_terms` (names or brands to favour). Reply: `text`, `words[{text,start,end}]`, `language`, `detection`, `pack`, `duration`,
`processing_seconds`.

**Noisy or quiet files.** Quiet files are made louder first. Where speech is heard for 1 s or more but the engine wrote
nothing, that stretch is read again in a simpler mode; its words have `uncertain: true`, and so does the reply. On 36
held-out clips with cafe or traffic noise, empty results fell from 5 to 2 with noise as loud as the voice, and from 14
to 4 with noise 5 dB louder. On noise with no speech it invented 3 words in 1 of 36 clips. Live audio does not have this.

## Live audio

`ws://127.0.0.1:8010/v1/stream?language=en&encoding=mulaw&sample_rate=8000`

Query: `language`, `encoding` (`pcm_s16le` default, `pcm_f32le`, `mulaw`, `alaw`), `sample_rate`
(8000–48000, default 16000), `beam`, `low_cpu=1`, `key_terms`. Wait for `ready`, send mono audio as binary messages
(20 ms is fine), then send `{"type":"finish"}`. The connection closes after 30 s without a message.

| Event | Meaning |
|---|---|
| `ready` | Send audio now |
| `speech_start`, `speech_end` | Voice activity, `at` in seconds. Any voice, not only the caller's |
| `partial` | Replaces the previous partial |
| `final` | New committed words |
| `turn` | End-of-turn probability. Only from packs that have that head; no event otherwise |
| `language` | The detected language, with its probability (not sent when you gave one code) |
| `done` | Full text, then the socket closes |
| `error` | `code`: `bad_request`, `busy`, `idle` or `engine_error` |

## Languages

`language` takes one of three forms. The more you narrow it, the better:

| Value | Meaning | Right language, all 324 clips | 108 clean clips |
|---|---|---|---|
| `hi` | That language, no detection | - | - |
| `en,hi` | Detect, but only among these | 84% | 87% |
| `auto` (default) | Detect among every language | 56% | 65% |
| `auto` with only 16 languages (`TINYASR_FETCH=0`) | Fewer ways to be wrong | 65% | 73% |

Measured on short local English, Hindi and Hinglish clips (Hinglish counts as `hi`); two thirds have added noise.

Detection chooses one language per file or live connection, not per sentence. The reply has
`detection: {language, probability, sure, top}`; treat `sure: false` as a guess. Live audio is held until the language
is chosen, after 1 to 3 s of speech. For Hinglish use `hi`: there is no Hinglish setting. Arabic dialects,
`hi-Deva`, `zh-Hant` and other spelling variants cannot be detected; send their code on its own.

`confidence=true` (files only) marks each word `high` or `low` by comparing two decodes. High words were right 83-92% of
the time and low words 34-53% on the same clips. It is not a probability and was not measured in other languages.

All 38 published packs work. One that is not in `TINYASR_HOME` is fetched from Hugging Face into memory the first time
it is used (about 35 MB, 4-20 s here), checked, and never written to disk. The last 6 fetched packs stay in memory.
Audio is never sent to Hugging Face.

Optional, for offline use: keep every pack (1.2 GB), or only some, on disk, then restart:

```powershell
.venv310gpu\Scripts\python.exe -m services.tinyasr_api.download
.venv310gpu\Scripts\python.exe -m services.tinyasr_api.download fr ja
```

## Settings

| Variable | Default |
|---|---|
| `TINYASR_HOME` | `D:\tinyasr-models` if it exists, else `%TEMP%\60db-e08-tinyasr` |
| `TINYASR_MAX_WORKERS` | 4. Each slot is one process, one job and about 200 MB |
| `TINYASR_MAX_UPLOAD_MB` | 100 |
| `TINYASR_FETCH` | 1. Set to 0 to use only the packs on disk |
| `TINYASR_NODE` | `node` on PATH |

When all slots are busy, files get HTTP 503 and streams get `busy`. A live call uses most of a CPU core.

## Before using this outside your machine

- TinyASR's code and weights are GPL-3.0-or-later. They stay outside this repository. Get a legal answer first.
- The plain command has no login or TLS and accepts connections from this computer only. Set `TINYASR_PASSWORD` to
  require a login (user name `demo`).
- For a short demo, `python -m services.tinyasr_api.share` starts a password-protected copy on port 8011 and opens a
  temporary public Cloudflare link. It needs `cloudflared` on PATH, in `CLOUDFLARED`, or at
  `D:\cloudflared\cloudflared.exe`. Audio passes through Cloudflare. The link changes every time.

## Tests

```powershell
$env:PYTHONIOENCODING='utf-8'
.venv310gpu\Scripts\python.exe scripts\run_tests_nopytest.py tests.test_tinyasr_api
```
