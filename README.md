# 60db tiny: streaming speech recognition for Hindi, English and Hinglish

A small speech-to-text model that transcribes while you speak. One model handles Hindi, Indian English and
Hindi-English mixing (Hinglish), with no language to choose. It runs on an ordinary laptop CPU.

**Status:** research project. The current model is **Model 2 V5**. It works as a local Windows microphone app and as a
browser demo. It has not been tested on phones.

> This repository holds code, configs, tests and docs only. Datasets, recordings and trained checkpoints are not included,
> so the microphone app and most evaluation scripts need files you must supply yourself.

## The model

| | |
|---|---|
| Architecture | Causal Zipformer2 encoder with an RNN-T decoder; an extra CTC head is used in training |
| Parameters | 16,256,669 |
| Checkpoint size | 62 MiB (FP32) |
| Vocabulary | 101 entries, character level (`tokenizers/cp_test4_v1.json`) |
| Input | 16 kHz mono audio, 80-bin log-Mel features |
| Streaming | 320 ms chunks, 2,560 ms of left context |
| Laptop CPU speed | Real-time factor 0.169 (about 6 times faster than real time) |

## Accuracy

Word error rate (WER) on the Vaani development set. Lower is better.

| Language | Clips | WER |
|---|---:|---:|
| Hindi | 691 | 25.41% |
| Hinglish | 550 | 30.53% |
| Indian English | 473 | 31.57% |
| **All** | **1,714** | **28.94%** |

These are development results, not a blind test. Real microphone speech can be much worse: a small reviewed sample of
14 microphone clips (67 words) scored 64.18% WER. Background noise and fast speech also raise the error rate. See
[MODEL_STATUS.md](MODEL_STATUS.md) for the noise, speed and later experiment results.

## Setup

The project was developed on Windows with Python 3.10, PyTorch 2.0.1 and an NVIDIA RTX 3050 laptop GPU. The `.cmd`
launchers expect a virtual environment named `.venv310gpu`.

```powershell
git clone https://github.com/Srashtiagrawal275/60-DB_tiny.git
cd 60-DB_tiny
py -3.10 -m venv .venv310gpu
.venv310gpu\Scripts\python.exe -m pip install torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
.venv310gpu\Scripts\python.exe -m pip install numpy==1.26.4 PyYAML sentencepiece onnx==1.16.2 onnxruntime==1.18.1
.venv310gpu\Scripts\python.exe -m pip install -r requirements-live-v5.txt
```

There is no complete requirements file yet, so some scripts may need extra packages.

### Check the install

These tests need no dataset or checkpoint. The other test files need extra packages, model files or local data:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.venv310gpu\Scripts\python.exe scripts\run_tests_nopytest.py tests.test_normalize tests.test_infra_diag tests.test_phase3_pipeline tests.test_phase3_training tests.test_conformer tests.test_hybrid tests.test_zipformer2
```

## Usage

**Microphone app.** Needs the V5 checkpoint at
`reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt`.

```powershell
.\Test-Microphone.cmd      # speak and see live text
.\Review-Microphone.cmd    # review the saved recordings
```

**Training.** Needs packed audio and manifests; the paths are set in each config.

```powershell
.venv310gpu\Scripts\python.exe -m src.training.train_arch configs\v4_full.yaml    # Zipformer2
.venv310gpu\Scripts\python.exe -m src.training.train configs\train_pilot_conformer.yaml    # earlier Conformer
```

**ONNX export**, in FP32 and INT8:

```powershell
.venv310gpu\Scripts\python.exe scripts\export_zipformer2_onnx.py --ckpt <run>\best.ckpt --out <folder>
```

**TinyASR API.** A separate local service that runs the third-party TinyASR models, not Model 2. See
[services/tinyasr_api/README.md](services/tinyasr_api/README.md).

## Folders

| Folder | Contents |
|---|---|
| `src/` | Features, models, tokenizers, training, decoding, streaming, evaluation |
| `configs/` | Model, data and training settings |
| `scripts/` | Data preparation, experiments, evaluation and export |
| `tests/` | Automated tests |
| `tokenizers/` | Character and subword vocabularies |
| `hf_model2/` | Browser demo and Hugging Face Space code |
| `kaggle/` | Kaggle training notebooks and helpers |
| `services/tinyasr_api/` | HTTP and WebSocket API for TinyASR |
| `stt-lab/` | Rust web server for trying TinyASR |
| `reports/` | Analysis scripts from each experiment (results are not included) |
| `docs/` | Plans, audits and reports |
| `third_party_reference/` | Original icefall Zipformer files, kept for reference |

## More documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): full technical design
- [MODEL_STATUS.md](MODEL_STATUS.md): current model and experiment decisions
- [EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md) and [RESEARCH_LOG.md](RESEARCH_LOG.md): experiment history
- [NEXT_ACTION.md](NEXT_ACTION.md): what comes next
- [Model card](hf_model2/MODEL_CARD.md): intended use and limitations

Some documents link to result files that are not in this repository.

## Licences

This project is released under the [MIT License](LICENSE), except for third-party code, which keeps its own licence:

- **Zipformer2 code**, adapted from [icefall](https://github.com/k2-fsa/icefall): Apache-2.0. This covers
  `src/models/zipformer2/`, its copy in `hf_model2/space/`, and `third_party_reference/`. See
  [LICENSE](src/models/zipformer2/LICENSE) and [PATCHES.md](src/models/zipformer2/PATCHES.md).
- **ONNX Runtime Web files** in `hf_model2/`: see [ORT-LICENSE.txt](hf_model2/live/ORT-LICENSE.txt).
- **TinyASR** is GPL-3.0-or-later. Its code and weights are not included here.
