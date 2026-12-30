from score import *
inv=json.loads((D/'inventory.json').read_text())
base='https://huggingface.co/TelegramMessenger/TinyASR/tree/7a22af6ecb5b28aab96afb92be6b528b079a4d7d'
github='https://github.com/dkaraush/tinyasr/blob/b73ffea21edba35461d3d651cb6f12960325fe7a'
intro=f"""# Language routing and rights

[Official Hugging Face repository]({base}) and [Rust runtime]({github}/README.md). All 38 runtime pack filenames from the HF model index are enumerated below. Language and script keys use their published config.json values. Only the two benchmark packs were downloaded and queried via the runtime. A language appearing in a pack does not establish automatic switching.

- Indian English was evaluated as English, tag en, in en-ru-uk. This is the English default indicated by the web interface. No separate Indian English tag was established. There is no oracle choice among the English packs.
- Hindi uses hi in hi-mr-ur. The loaded binary also reports hi-Deva, mr, mr-Deva and ur. Marathi and Urdu recognition quality is untested.
- Natural mixed-script targets use hi throughout. No explicit en+hi pair or Hinglish setting was identified in the release inventory. This is an exploratory out-of-scope test. Latin output is possible. See observed switch retention in error_analysis.md. No predicted language ID, reference-conditioned selection, post-hoc best-of-pack or transliteration.
- HF metadata says gpl-3.0. The [publisher's README]({github}/README.md#license) explicitly includes models under GPL version 3 or later. The shipped [LICENSE]({github}/LICENSE) is the GPLv3 text. Distribution of covered works can trigger notice, corresponding-source and copyleft requirements under sections 4–6. This local evaluation grants no clearance to ship or link these components. Review the exact artifact terms and integration boundary before redistribution. No Telegram model, runtime, or vendor source was placed in this project. The local host calls the published ABI. Recordings and original references also remain private evaluation material.

| Pack | Architecture | Published language keys | Compressed bytes |
|---|---|---|---:|
"""
for k,v in inv.items():intro+=f"| {k} | {v['architecture']} | {', '.join(v['languages'])} | {v['bytes']} |\n"
(D/'language_support.md').write_text(intro,encoding='utf8')
a=f"""# Verified model differences

Sources include [official model files]({base}/models), [English]({base}/checkpoints/float32/en-ru-uk), [Hindi]({base}/checkpoints/float32/hi-mr-ur), [runtime]({github}/src/model.rs), [session implementation]({github}/src/session.rs), [C interface]({github}/include/tinyasr.h), and [web host]({github}/web/index.html). V5 uses src/streaming/live_v5.py, src/models/zipformer2/asr_model.py, src/streaming/v5_r1.py and scripts/e03_stream_beam.py.

## Confirmed differences

| Property | V5 average | Tiny English | Tiny Hindi |
|---|---|---|---|
| Neural architecture | Zipformer2 RNN-T with auxiliary CTC | Zipformer with token-and-duration transducer (TDT) | Zipformer with TDT |
| Layers by stack | 2/2/2/2/2/2 | 2/2/3/3/3/2 | 2/2/3/3/3/2 |
| Stack widths | 192/224/224/224/224/192 | 192/256/384/512/384/256 | same as English |
| Feed-forward base widths | 448/576/640/640/576/448 | 512/768/1024/1536/1024/768 | same as English |
| Internal divisors | 1/2/4/8/4/2 | same | same |
| Attention heads | 4/4/4/8/4/4 | same | same |
| Query/key, value, positional head, positional input | 32,12,4,48 | same | same |
| Convolution kernels | 31/31/15/15/15/31 | same | same |
| Chunk, direct left history | 320 ms, 2560 ms | 320 ms, 2560 ms | 640 ms, 2560 ms |
| Predictor and joiner widths | 256 / 256 | 512 / 512 | 512 / 512 |
| Prefix processing | Grouped convolution over eight codepoints | Two-token convolution plus gated LSTM history | Same |
| Alphabet / output projection | 101 codepoints | 3,104 subword slots | 7,712 subword slots |
| Selected first language block plus 32 shared rows | All 101 | 1,056 | 1,568 |
| Storage | Float32, 65,245,251 bytes | TZF3, 33,400,935 gzip bytes | TZF6, 31,845,582 gzip bytes |
| Runtime | PyTorch CPU | Official single-thread WASM through Node | Same |
| Live vs final | Online greedy or revisable beam 4 | Greedy streaming with internal redecodes, beam 4 final | Same |

Confirmed via actual binary inspection. See inventory.json for tensor shape and bit counts. The Hindi and English runtime packs contain decoder.lstm.weight_ih_l0, decoder.lstm_proj.weight and a five-output joiner.duration_linear.weight. The published two-token context refers to the convolution only. This corrects the earlier interpretation that TinyASR uses only a two-token predictor. Its TDT head can advance acoustic time by a predicted duration. Its vocabulary is constrained by the selected language. It does not score every vocabulary slot for every language. Model names alone are insufficient to establish these behaviors.

| Pack | INT4 values | INT8 values | Float32 values | Stored tensor elements |
|---|---:|---:|---:|---:|
"""
for k in ['en-ru-uk','hi-mr-ur']:
 v=inv[k];e=v['elements']
 a+=f"| {k} | {e['int4']:,} | {e['int8']:,} | {e['float32']:,} | {v['total']:,} |\n"
a+="""
Stored tensor counts exclude packing padding and quantization scales. They include any buffers and auxiliary components. They are not an exact trainable parameter count. The V5 model has 16,256,669 parameters by PyTorch enumeration. The float checkpoint headers differ from the packaged tensors, so exact original trainable Tiny counts are unverified. The two compressed ASR packs together require 65,246,517 bytes plus 1,936,861 bytes for shared Silero VAD and 880,296 bytes for the benchmark WASM. Only one pack was loaded per worker. This is not a complete installed application size.

Both families cache attention and causal convolution inputs. The centered convolution is confined to the current chunk with learned edge scaling. V5 consumes 45 ten-millisecond features for a regular block. The Tiny runtime window formula is twice the chunk positions plus 13 feature frames (45 English, 77 Hindi). Within-block attention includes later frames of the current block. Session segmentation, VAD and full-context revisions add separate dependencies. The final API can use future audio. Do not infer first-partial latency from the chunk size.

## Evidence limits

- Measured system-level performance differences and the direct file beam versus greedy contrast appear in README.md and paired.csv. The same TinyASR file engine and pack were used for widths 1 and 4. No isolated streaming-only finalized transcript is exposed by this web API.
- Plausible explanations include a wider acoustic encoder, longer predictor memory, fewer subword decisions, duration prediction, recognition conditioned on a known language, different training exposure and second-pass revision. The paired comparison alone cannot assign causality to those mechanisms.
- The public zipformer_v9a training script supports random contexts when configured for causal training. Exact dynamic training settings, hours by language, all data overlap with our recordings and the loss mixture for these weights remain unverified. A public training recipe is not a run log.
- The native Rust performance claims cannot be transferred to this x86 WebAssembly test. Compression, runtime optimization, tokenization, model size, inference libraries and pass count vary together.
"""
(D/'model_comparison.md').write_text(a,encoding='utf8')
