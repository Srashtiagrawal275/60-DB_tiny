---
title: 60db Model 2
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
---
# 60db Model 2 V5

Record or upload speech in Hindi, English or Hinglish. Use a recent desktop browser with WebAssembly SIMD. If the embedded microphone is blocked, open the app in its own tab and allow microphone access, or use an audio file.

The browser downloads the FP32 model and runs inference locally. No application server receives the audio. The weights are available to anyone granted access to this private Space.

Model 2 averages updates 36,200 and 36,450. Source checkpoint SHA-256 bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a. The original PyTorch pipeline measured 71.06% word accuracy on 1,714 Vaani development clips and 35.82% on 14 reviewed microphone clips. Word accuracy is 100% minus WER. These are reference figures, not measured browser scores. Browser resampling and fixed-chunk final padding may affect results.

Includes Zipformer2 components from icefall under Apache 2.0 and ONNX Runtime Web 1.22.0 under MIT. See the accompanying licenses.
