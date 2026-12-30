# V5 capture and streaming diagnostics · 22 December 2026

## Local Chrome results

The local build uses the system microphone by default and retains raw processing as the baseline. Use the selector to pin one device for comparisons. Track settings reflect what Chrome reported. Unknown means the browser did not report a setting.

Headless Chrome used English-01.wav as a simulated input for about 5.5 seconds per setting. All five trials produced multiple partials, flushed normally, showed no detected worklet gaps or stalls, and matched browser playback after conversion to 16-bit WAV. No physical microphone was used.

| Requested | Reported enabled | First words ms | Stop to final ms | Max pending ms | Full-scale samples |
|---|---|---:|---:|---:|---:|
| Raw | None | 480 | 36 | 47 | 3 |
| Browser defaults | Suppression, gain, echo | 480 | 31 | 47 | 0 |
| Noise only | Suppression | 475 | 38 | 47 | 0 |
| Gain only | Gain | 486 | 32 | 47 | 7 |
| Echo only | Echo | 476 | 32 | 15 | 2 |

First words are measured from start of capture, including initial silence. Pending audio is an estimate at partial delivery after subtracting window lookahead. Full-scale counts are a warning, not proof of audible clipping. Worklet gaps measure missing render frames between nonempty inputs. They cannot detect upstream loss concealed by inserted silence. These timings do not predict phone performance or establish which mode is most accurate.

## Final transcript mismatch

Each of the nine original clips produced the same browser output in file mode and with 512- and 1901-sample packets (18/18 comparisons). Seven matched saved Python results. Hindi-03 and Hinglish-03 ended in ह instead of है in both Chrome runs. The earlier Python probe matched saved words on all nine. These two differences are independent of microphone hardware and browser packet size.

The browser worker builds a full 45-frame window with zero-filled PCM at the end and limits decoder output count. Python V5Stream._finish uses only complete feature windows and pads after convolution, with valid-length handling in the encoder. The final windows had 28 and 13 real feature frames respectively. This is a candidate explanation. Confirm by comparing final features, encoder outputs and token logits using identical PCM and testing a length-aware ONNX tail export. Preserve both cases as regression fixtures. Do not append text heuristically.

## Reproduction

From project root run the following with Node and Chrome installed.

~~~powershell
.venv310gpu\Scripts\python.exe hf_model2/build_live.py
node hf_model2/test_worklet.js
node hf_model2/test_capture.js
~~~

The worklet test passed seven lengths including zero, partial buffers and 60 seconds, stereo downmix and simulated gap detection. Browser result columns are filename, saved transcript match, 512-sample match, 1901-sample match and differing browser text. The script reports cross-runtime mismatches separately from capture failures.

## Physical microphone follow-up

Run the following locally and visit http://127.0.0.1:8765 in Chrome. Stop the server with Ctrl+C after testing.

~~~powershell
.venv310gpu\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory hf_model2/live
~~~

Pin one microphone. Compare Raw, Browser defaults and Noise suppression only in randomized order. Use the same spoken prompts and distance across quiet, steady fan and competing speech, at normal and naturally fast rates in each language. Repeat each condition, record verified reference words and actual track settings, and compare final word errors and latency. Use gain-only trials for low input and echo-only trials during speaker playback. Check whether replay changes the result. Repeat on phones over an authorized secure origin. Keep audio local unless separately authorized. No deployment or training was performed.
