"""Streaming CPU benchmark of an exported Zipformer2 transducer, in a process WITHOUT PyTorch
(only onnxruntime + numpy), so the memory numbers reflect the inference runtime.

Runs the encoder chunk by chunk over --seconds of synthetic features, plus a greedy-decoding
loop (one joiner call per encoder frame, one decoder call per emitted token at --frames-per-token).
Reports RTF, per-chunk latency, and the process working set before loading / after loading /
peak (Windows: GetProcessMemoryInfo; other OS: ru_maxrss).

    python scripts/ort_stream_bench.py <export_dir> --suffix .int8 --threads 1
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def mem_mb():
    if sys.platform != "win32":
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        return r, r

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
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--suffix", default=".int8")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--frames-per-token", type=float, default=6.0)
    a = ap.parse_args()
    d = Path(a.export_dir)
    m0 = mem_mb()
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    enc = ort.InferenceSession(str(d / f"encoder{a.suffix}.onnx"), so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(d / f"decoder{a.suffix}.onnx"), so, providers=["CPUExecutionProvider"])
    joi = ort.InferenceSession(str(d / f"joiner{a.suffix}.onnx"), so, providers=["CPUExecutionProvider"])
    m1 = mem_mb()
    meta = enc.get_modelmeta().custom_metadata_map
    T, step = int(meta["T"]), int(meta["decode_chunk_len"])
    ctx = int(dec.get_modelmeta().custom_metadata_map["context_size"])
    states = {}
    for i in enc.get_inputs()[1:]:
        shape = [1 if not isinstance(s, int) else s for s in i.shape]
        states[i.name] = np.zeros(shape, dtype=np.int64 if "int64" in i.type else np.float32)
    n = int(a.seconds * 100 / step)
    rng = np.random.default_rng(0)
    feats = (rng.standard_normal((1, step * n + (T - step), 80)) * 2 - 8).astype(np.float32)
    y = np.zeros((1, ctx), dtype=np.int64)
    dout = dec.run(None, {"y": y})[0]
    lat, frames, t_all = [], 0, time.perf_counter()
    for c in range(n):
        t0 = time.perf_counter()
        res = enc.run(None, {"x": feats[:, c * step:c * step + T], **states})
        eo = res[0]
        states = {k: v for k, v in zip(list(states), res[1:])}
        for f in range(eo.shape[1]):
            joi.run(None, {"encoder_out": eo[:, f], "decoder_out": dout})
            frames += 1
            if frames % max(1, int(a.frames_per_token)) == 0:
                dout = dec.run(None, {"y": y})[0]
        lat.append(time.perf_counter() - t0)
    wall = time.perf_counter() - t_all
    m2 = mem_mb()
    lat = np.array(lat) * 1000
    audio = n * step / 100
    sizes = {p.name: round(p.stat().st_size / 2**20, 3) for p in d.glob(f"*{a.suffix}.onnx")} if a.suffix else {}
    print(json.dumps({"suffix": a.suffix, "threads": a.threads, "audio_seconds": audio, "wall_seconds": round(wall, 3),
                      "rtf": round(wall / audio, 4), "chunk_ms_mean": round(float(lat.mean()), 2),
                      "chunk_ms_p95": round(float(np.percentile(lat, 95)), 2),
                      "chunk_ms_max": round(float(lat.max()), 2), "chunk_audio_ms": step * 10,
                      "working_set_mb": {"before_load": round(m0[0], 1), "after_load": round(m1[0], 1),
                                         "after_run": round(m2[0], 1), "peak": round(m2[1], 1)},
                      "model_files_mb": sizes, "onnxruntime": ort.__version__}))


if __name__ == "__main__":
    main()
