---
title: 60db Model 2 Live
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
models:
- 60db-ai/model-2-v5-stt
---
# 60db Model 2 live inference

The private demo runs the FP32 ONNX average of updates 36,200 and 36,450 in your browser. Use a recent desktop browser with WebAssembly SIMD. The first visit fetches about 78 MB. Keep the tab open to reuse the initialized model. If browser storage is available the app verifies and caches the model files for subsequent visits. Private browsing, storage eviction or changing devices may cause a fresh download. Authorized members can access the weights. Use a trusted device and remove the model cache on shared devices.

Record speech, choose an audio file, or select one of three Vaani development examples. These samples are transcribed on demand. No audio leaves the browser through the app. The model card documents benchmark limitations. See the included icefall and ONNX Runtime license notices.
