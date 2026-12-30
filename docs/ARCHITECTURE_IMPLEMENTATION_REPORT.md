# Architecture redesign — implementation report (Day 1 checkpoint, 2026-12-14)

**Summary:** arm C (compact causal Zipformer2 transducer + auxiliary CTC, 16.9 M params, 19.67 MiB INT8) is
implemented in an isolated directory, passes 13/13 unit tests, trains end-to-end in a 14-update plumbing smoke test,
and exports to streaming ONNX + INT8 with measured size/speed. **No model has been trained; no accuracy or
word-recognition claim is made.** The fit test (stage 1) is prepared and waits for the owner's approval.

## 1. Brief checklist
| Brief item | Status | Where |
|---|---|---|
| Audit before implementation | done | `ARCHITECTURE_REDESIGN_RESEARCH.md` §1–3 (13 questions with evidence) |
| GRU comparability check | done — not comparable (budget, data, augmentation differ) | RESEARCH Q13 |
| Verify Zipformer2 reference | done (icefall 27e14b33, Apache-2.0) | RESEARCH §4 |
| Compact configuration | `zf2_c17` | `ARCHITECTURE_REDESIGN_SPEC.md`, `configs/model_zipformer2.yaml` |
| Exact parameter count | 16,931,699 (V=1024), 16,701,299 on device | `ARCHITECTURE_PARAMETER_BUDGET.md` |
| Isolated implementation, no pretrained weights | done; random init only; nothing existing modified (`git status`: 0 modified tracked files) | `src/models/zipformer2/` |
| RNN-T + aux CTC losses | done (full torchaudio RNN-T; pruned needs k2, no Windows build) | SPEC §3 |
| Tokenizer redesign (unigram vs BPE, 1024–1536) | study done; BPE 1024 frozen as arm C2, codepoint kept as C1 | RESEARCH §5.1 |
| Unit tests | 13/13 pass; existing hybrid + conformer suites still pass (41/41 together) | `tests/test_zipformer2.py` |
| Fit test A/B/C on small clean subset, aug off | **prepared, not run** (needs approval) | `ARCHITECTURE_COMPARISON_PLAN.md`, `configs/arch_fit_*.yaml` |
| Short V3 pilot | after stage 1, separate approval | COMPARISON_PLAN §3 |
| ONNX / INT8 export, size, RTF, latency, RAM | done on untrained weights (laptop CPU) | `MOBILE_EXPORT_AND_QUANTIZATION.md` |
| Per-run records (config, seed, manifest hash, tokenizer hash, checkpoint) | built into `train_arch.py` (`meta.json` + in every checkpoint) | SPEC §5 |

## 2. What was built (all new files)
- `scripts/vendor_zipformer2.py` → `src/models/zipformer2/` (7 vendored files + `LICENSE` + `PATCHES.md`): k2,
  icefall, lhotse dependencies removed; every patch asserted and logged; no model math changed.
- `src/models/zipformer2/asr_model.py` — model wrapper with the existing model interface.
- `src/training/train_arch.py` — trainer (ScaledAdam + Eden, AMP, accumulation, icefall batch-count schedules,
  resume, fit-set evaluation `val: __train__`, RNN-T + CTC greedy evaluation via the existing `evaluate()`).
- `configs/model_zipformer2.yaml`, `configs/arch_fit_{A_conformer,B_gru,C1_zf2_cp,C2_zf2_bpe1024}.yaml`.
- `tokenizers/spm_bpe1024_v3_v1.{json,model}` (new artifact; existing tokenizers untouched).
- `D:/STT-60db-data/packed/arch_fit_v1.jsonl` + `.meta.json` (new index-only list, 664 clips; no audio copied).
- `scripts/tokenizer_study.py`, `scripts/arch_fit_subset.py`, `scripts/export_zipformer2_onnx.py`,
  `scripts/ort_stream_bench.py`.
- Reference copies (read-only, never executed): `third_party_reference/icefall_zipformer_2026-12-14/` plus
  `export-onnx-streaming.py`, `onnx_pretrained-streaming.py`, `scaling_converter.py` fetched at the same commit.
- Packages: onnx 1.16.2 + onnxruntime 1.18.1 (+ protobuf, flatbuffers, coloredlogs, humanfriendly, pyreadline3)
  added to `.venv310gpu` with `--no-deps`; existing packages unchanged.

## 3. Problems found and fixed during implementation
1. **Predictor start state mismatch (my wrapper, fixed):** training left-pads the stateless predictor with a zero
   vector before the blank; my first decoder started from `[blank, blank]`. Caught by
   `test_blank_and_predictor_state`; decoding now starts from `[-1, blank]` (zero embedding + blank), as icefall.
2. **Wrong-size ONNX for untrained models:** identical deep-copied layers were de-duplicated by the exporter (file
   33 MiB instead of 63 MiB fp32; INT8 then *larger* than fp32). Export with distinct weights; first export kept as
   `experiments/arch_redesign/export_random_v1024_SUPERSEDED_dedup/`.
3. **Non-streaming conversion used by mistake:** `convert_scaled_to_non_scaled(is_onnx=True)` is icefall's
   non-streaming path (scripted modules break tracing of the streaming graph); streaming export uses the default.
4. **Memory measurement:** in-process numbers included PyTorch (~314 MB); moved to a separate process without PyTorch.
5. Test-design corrections (not code bugs): the last output frame legitimately sees 130 ms past the clip end
   (padding test excludes it); the reference's unused `layers.N.bypass_scale` gets no gradient by design.

## 4. Smoke test (plumbing only)
`experiments/arch_redesign/smoke_trainer_cp/` — 48 clips, 14 updates, codepoint: loss 15.7 → 10.5, checkpoints,
`meta.json`, hypotheses written; resume from update 10 verified. CER 1.0 (expected after 14 updates; not a result).

## 5. Open decisions for the owner
1. Approve stage 1 (four fit-test runs, ≈ 2 h on the laptop GPU, configs listed in COMPARISON_PLAN §1).
2. Size margin: 19.67 MiB = 20.63 MB (MOBILE §3).
3. Feature front-end for deployment (MOBILE §4) — before the stage-2 pilot.
4. Augmentation setting for the stage-2 pilot (COMPARISON_PLAN §3).
5. Still pending from before: HF upload decision (V2 vs V3).
