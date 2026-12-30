"""Export the compact Zipformer2 transducer to streaming ONNX (sherpa-onnx layout) + INT8, and measure it.

Wrappers and metadata follow icefall egs/librispeech/ASR/zipformer/export-onnx-streaming.py
(commit 27e14b33, Apache-2.0; copy in third_party_reference/). Differences, by design:
  * global CMVN of this project is folded into the encoder graph (input = raw 80-bin log-Mel);
  * the input features are THIS project's LogMel (src/audio/features.py), NOT kaldi fbank —
    see docs/MOBILE_EXPORT_AND_QUANTIZATION.md before using sherpa-onnx's own front-end.

Outputs (into --out): encoder/decoder/joiner .onnx (fp32) and .int8.onnx (dynamic INT8: MatMul
[+Gather for the decoder], as icefall), report.json with sizes, PyTorch-vs-ORT equivalence,
streaming RTF, per-chunk latency and peak process memory (Windows working set).

    python scripts/export_zipformer2_onnx.py --random-init --vocab 1024 --out experiments/arch_redesign/export_random_v1024
    python scripts/export_zipformer2_onnx.py --ckpt <run>/best.ckpt --out <dir>
"""
import argparse
import ctypes
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.models.zipformer2.asr_model import EMBED_PAD, Zipformer2Transducer  # noqa: E402
from src.models.zipformer2.scaling_converter import convert_scaled_to_non_scaled  # noqa: E402


def peak_working_set_mb():
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return float("nan"), float("nan")
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20


class OnnxEncoder(nn.Module):
    """icefall OnnxEncoder + this project's CMVN at the input."""

    def __init__(self, m: Zipformer2Transducer):
        super().__init__()
        self.encoder, self.encoder_embed, self.encoder_proj = m.encoder, m.encoder_embed, m.joiner.encoder_proj
        self.register_buffer("mean", m.cmvn_mean.clone())
        self.register_buffer("std", m.cmvn_std.clone())
        self.chunk_size = m.chunk_size
        self.left_context_len = m.left_context_frames
        self.pad_length = EMBED_PAD

    def forward(self, x, states):
        x = (x - self.mean) / self.std
        N = x.size(0)
        T = self.chunk_size * 2 + self.pad_length
        x_lens = torch.tensor([T] * N, device=x.device)
        x, x_lens, new_embed = self.encoder_embed.streaming_forward(x=x, x_lens=x_lens, cached_left_pad=states[-2])
        mask = torch.zeros(N, self.chunk_size, dtype=torch.int32)
        processed = states[-1]
        pmask = torch.arange(self.left_context_len, device=x.device).expand(N, self.left_context_len)
        pmask = (processed.unsqueeze(1) <= pmask).to(torch.int32).flip(1)
        mask = torch.cat([pmask, mask], dim=1)
        enc, _, new_states = self.encoder.streaming_forward(x=x.permute(1, 0, 2), x_lens=x_lens,
                                                            states=states[:-2], src_key_padding_mask=mask)
        enc = self.encoder_proj(enc.permute(1, 0, 2))
        return enc, new_states + [new_embed, (processed + x_lens).to(states[-1].dtype)]

    def get_init_states(self, batch_size=1):
        st = self.encoder.get_init_states(batch_size, torch.device("cpu"))
        st.append(self.encoder_embed.get_init_states(batch_size, torch.device("cpu")))
        st.append(torch.zeros(batch_size, dtype=torch.int64))
        return st


class OnnxDecoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.decoder, self.decoder_proj = m.decoder, m.joiner.decoder_proj

    def forward(self, y):
        return self.decoder_proj(self.decoder(y, need_pad=False).squeeze(1))


class OnnxJoiner(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.output_linear = m.joiner.output_linear

    def forward(self, encoder_out, decoder_out):
        return self.output_linear(torch.tanh(encoder_out + decoder_out))


def add_meta(path, meta):
    import onnx
    model = onnx.load(str(path))
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.save(model, str(path))


def load_model(args):
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        meta = ck["meta"]
        m = Zipformer2Transducer(80, meta["vocab"], **meta["preset"])
        m.load_state_dict(ck["model"])
        return m, {"ckpt": str(args.ckpt), "vocab": meta["vocab"], "preset": meta["preset"]}
    preset = yaml.safe_load(open(ROOT / "configs/model_zipformer2.yaml", encoding="utf-8"))["presets"][args.preset]
    torch.manual_seed(0)
    m = Zipformer2Transducer(80, args.vocab, **preset)
    m.set_cmvn(torch.randn(80) * 2 - 8, torch.rand(80) + 1.5)  # arbitrary, non-trivial CMVN for the checks
    # icefall deep-copies one initialised layer per stack, so untrained layers are identical and the ONNX
    # exporter de-duplicates them (file ~half size). Trained layers differ: perturb every tensor to measure
    # the real size.
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 1e-3 * (p.abs().mean() + 1e-3))
    return m, {"ckpt": None, "random_init": True, "vocab": args.vocab, "preset": args.preset}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--preset", default="zf2_c17")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=30.0, help="audio length for the RTF measurement")
    args = ap.parse_args()
    assert args.ckpt or args.random_init
    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    m, info = load_model(args)
    m.eval()
    ref = Zipformer2Transducer(80, info["vocab"], **(info["preset"] if isinstance(info["preset"], dict) else
                               yaml.safe_load(open(ROOT / "configs/model_zipformer2.yaml"))["presets"][info["preset"]]))
    ref.load_state_dict(m.state_dict())
    ref.eval()                                            # unconverted PyTorch model = reference
    convert_scaled_to_non_scaled(m, inplace=True)  # streaming export: is_onnx=False, as icefall
    enc_w, dec_w, join_w = OnnxEncoder(m).eval(), OnnxDecoder(m).eval(), OnnxJoiner(m).eval()
    report = {"model": info, "params_pytorch_total": ref.num_params(),
              "params_on_device": {"encoder+encoder_proj": sum(p.numel() for p in enc_w.parameters()),
                                   "decoder+decoder_proj": sum(p.numel() for p in dec_w.parameters()),
                                   "joiner_output": sum(p.numel() for p in join_w.parameters())}}

    # ---- encoder ----
    enc_w.encoder.__class__.forward = enc_w.encoder.__class__.streaming_forward
    T = m.chunk_size * 2 + EMBED_PAD
    init = enc_w.get_init_states()
    in_names, out_names, dyn = ["x"], ["encoder_out"], {"x": {0: "N"}, "encoder_out": {0: "N"}}
    kinds = ["cached_key", "cached_nonlin_attn", "cached_val1", "cached_val2", "cached_conv1", "cached_conv2"]
    for i in range(len(init[:-2]) // 6):
        for j, k in enumerate(kinds):
            ax = {1: "N"} if j < 4 else {0: "N"}
            in_names.append(f"{k}_{i}")
            out_names.append(f"new_{k}_{i}")
            dyn[f"{k}_{i}"] = ax
            dyn[f"new_{k}_{i}"] = ax
    for k in ("embed_states", "processed_lens"):
        in_names.append(k)
        out_names.append(f"new_{k}")
        dyn[k] = {0: "N"}
        dyn[f"new_{k}"] = {0: "N"}
    enc_f = out / "encoder.onnx"
    torch.onnx.export(enc_w, (torch.rand(1, T, 80), init), str(enc_f), opset_version=13,
                      input_names=in_names, output_names=out_names, dynamic_axes=dyn)
    e = m.encoder
    add_meta(enc_f, {"model_type": "zipformer2", "version": "1", "model_author": "STT-60db-tiny (from scratch)",
                     "comment": "streaming zipformer2; input = project LogMel (not kaldi fbank); CMVN inside",
                     "decode_chunk_len": m.chunk_size * 2, "T": T,
                     "num_encoder_layers": ",".join(map(str, e.num_encoder_layers)),
                     "encoder_dims": ",".join(map(str, e.encoder_dim)),
                     "cnn_module_kernels": ",".join(map(str, e.cnn_module_kernel)),
                     "left_context_len": ",".join(str(m.left_context_frames // k) for k in e.downsampling_factor),
                     "query_head_dims": ",".join(map(str, e.query_head_dim)),
                     "value_head_dims": ",".join(map(str, e.value_head_dim)),
                     "num_heads": ",".join(map(str, e.num_heads))})
    # ---- decoder / joiner ----
    dec_f, join_f = out / "decoder.onnx", out / "joiner.onnx"
    y = torch.zeros(10, m.context_size, dtype=torch.int64)
    torch.onnx.export(dec_w, y, str(dec_f), opset_version=13, input_names=["y"], output_names=["decoder_out"],
                      dynamic_axes={"y": {0: "N"}, "decoder_out": {0: "N"}})
    add_meta(dec_f, {"context_size": m.context_size, "vocab_size": m.vocab_size})
    J = m.joiner.output_linear.in_features
    torch.onnx.export(join_w, (torch.rand(11, J), torch.rand(11, J)), str(join_f), opset_version=13,
                      input_names=["encoder_out", "decoder_out"], output_names=["logit"],
                      dynamic_axes={"encoder_out": {0: "N"}, "decoder_out": {0: "N"}, "logit": {0: "N"}})
    add_meta(join_f, {"joiner_dim": J})
    for f, ops in ((enc_f, ["MatMul"]), (dec_f, ["MatMul", "Gather"]), (join_f, ["MatMul"])):
        quantize_dynamic(model_input=str(f), model_output=str(f.with_suffix(".int8.onnx")),
                         op_types_to_quantize=ops, weight_type=QuantType.QInt8)
    sizes = {p.name: round(p.stat().st_size / 2**20, 3) for p in sorted(out.glob("*.onnx"))}
    report["file_mb"] = sizes
    report["total_mb_fp32"] = round(sum(v for k, v in sizes.items() if ".int8." not in k), 3)
    report["total_mb_int8"] = round(sum(v for k, v in sizes.items() if ".int8." in k), 3)

    # ---- equivalence: PyTorch streaming encoder vs ORT fp32 / int8, 10 chunks ----
    g = torch.Generator().manual_seed(0)
    n_chunks = 10
    feats = torch.randn(1, m.chunk_size * 2 * n_chunks + EMBED_PAD, 80, generator=g) * 2 - 8
    step = m.chunk_size * 2
    with torch.no_grad():
        st, ref_out = ref.init_stream_state(1, "cpu"), []
        for c in range(n_chunks):
            o, st = ref.forward_chunk(feats[:, c * step:c * step + T], st)
            ref_out.append(ref.joiner.encoder_proj(o))
        ref_out = torch.cat(ref_out, 1).numpy()

    def ort_stream(path, threads, chunks_feats):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        states = [s.numpy() for s in enc_w.get_init_states()]
        outs, lat = [], []
        for x in chunks_feats:
            feed = {"x": x}
            feed.update({n: s for n, s in zip(in_names[1:], states)})
            t0 = time.perf_counter()
            res = sess.run(None, feed)
            lat.append(time.perf_counter() - t0)
            outs.append(res[0])
            states = res[1:]
        return np.concatenate(outs, 1), lat

    chunks = [feats[:, c * step:c * step + T].numpy() for c in range(n_chunks)]
    eq = {}
    for name in ("encoder.onnx", "encoder.int8.onnx"):
        o, _ = ort_stream(out / name, 1, chunks)
        d = np.abs(o - ref_out)
        eq[name] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                    "ref_mean_abs": float(np.abs(ref_out).mean()),
                    "cosine": float((o * ref_out).sum() / (np.linalg.norm(o) * np.linalg.norm(ref_out)))}
    with torch.no_grad():
        yy = torch.randint(0, m.vocab_size, (5, m.context_size), generator=g)
        dref = ref.joiner.decoder_proj(ref.decoder(yy, need_pad=False).squeeze(1)).numpy()
    for name in ("decoder.onnx", "decoder.int8.onnx"):
        sess = ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"])
        d = sess.run(None, {"y": yy.numpy()})[0]
        eq[name] = {"max_abs_diff": float(np.abs(d - dref).max()), "ref_mean_abs": float(np.abs(dref).mean())}
    report["equivalence_vs_pytorch"] = eq

    # ---- speed / latency / memory: separate process without PyTorch (scripts/ort_stream_bench.py) ----
    import subprocess
    perf = {}
    for suffix in (".int8", ""):
        for threads in (1, 2, 4):
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "ort_stream_bench.py"), str(out),
                                "--suffix", suffix, "--threads", str(threads), "--seconds", str(args.seconds)],
                               capture_output=True, text=True, timeout=1800)
            perf[f"{'int8' if suffix else 'fp32'}_threads_{threads}"] = (json.loads(r.stdout.strip().splitlines()[-1])
                                                                         if r.returncode == 0 else r.stderr[-2000:])
    report["cpu_perf"] = perf
    report["host"] = {"cpu": __import__("platform").processor(), "onnxruntime": ort.__version__,
                      "torch": torch.__version__}
    report["algorithmic_latency_ms"] = {"chunk": m.chunk_size * 20, "feature_lookahead": EMBED_PAD * 10,
                                        "total_before_compute": m.chunk_size * 20 + EMBED_PAD * 10}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
