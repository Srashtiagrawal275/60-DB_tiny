---
language:
- hi
- en
pipeline_tag: automatic-speech-recognition
tags:
- hinglish
- zipformer
- onnx
- speech-recognition
---
# 60db Model 2 V5

[Private browser demo](https://huggingface.co/spaces/60db-ai/model-2-v5-stt) · [Model files](https://huggingface.co/spaces/60db-ai/model-2-v5-stt/tree/main)

## Model

A causal Zipformer2 speech recognizer for Hindi, Indian English and Hindi-English code-switching. The original 16,256,669-parameter checkpoint averages updates 36,200 and 36,450 equally. The demo uses an FP32 ONNX encoder, predictor and joiner with greedy RNN-T decoding. It uses a 101-token codepoint vocabulary and a predictor context of eight tokens.

## Intended use

Internal evaluation of short speech recordings. Record or upload 0.25 to 60 seconds of speech in a browser with WebAssembly SIMD. Review transcripts manually before using them. The app processes audio in the browser. Authorized Space users can download its model assets.

## Evaluation

The original PyTorch pipeline produced these results. WER and CER use summed edit counts divided by reference word and character counts. Word accuracy is 100% minus WER.

| Dataset | Clips | WER | Word accuracy |
|---|---:|---:|---:|
| Vaani development, all three groups | 1,714 | 28.94% | 71.06% |
| Vaani Hindi | 691 | 25.41% | 74.59% |
| Vaani Hinglish | 550 | 30.53% | 69.47% |
| Vaani Indian English | 473 | 31.57% | 68.43% |
| Reviewed microphone sample | 14 | 64.18% | 35.82% |

Vaani had 7,047 edits over 24,351 reference words using the prepared evaluation text. Microphone scoring ignored case and punctuation and used 67 reference words, with 43 word edits and 119 character edits over 335 characters. Nine additional microphone clips had no scored references. The baseline and average tied on this small sample. Repeated phrases and limited speaker coverage restrict generalization.

The browser uses mono 16 kHz audio, 80-bin log-Mel features and fixed chunks. Browser resampling and final padding can change outputs. In a local browser check, 12 of 14 transcripts exactly matched the trimmed PyTorch outputs. The total was still 43 word edits. The full Vaani benchmark has not been rerun in the browser.

## Limitations and provenance

Watch for word substitutions, script switching, names, numbers, spacing and missed short words. The benchmark is not a guarantee of microphone accuracy. Training data provenance and permissions for broader distribution require separate review. Third-party licenses in the Space apply to their respective components.

Source averaged checkpoint SHA-256 — bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a

Tokenizer file SHA-256 — 31b9e2af4b8429e2aaa4bc59a144ac6c1c9064f2bf6b87e936877372aab338c7
