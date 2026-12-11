"""Per-clip audio-quality scores for the IndicVoices clips in v1_train (read-only; owner request 2026-12-08:
keep only the cleanest IndicVoices Hindi instead of dropping all of it).

Signal-only measures (no external ASR model):
  snr_db      : frame-energy SNR estimate = 95th - 10th percentile of 25 ms frame energies (dB). Low = noisy.
  active_frac : share of frames more than 10 dB above the noise floor (speech activity).
  floor_dbfs  : noise floor level (10th percentile frame energy, dBFS).
  v2 (2026-12-08): frames below -85 dBFS (digital silence, common in Conversation clips) are excluded from the
  percentiles; dsil_frac = their share. hf_ratio = share of speech-frame energy above 4 kHz (~0 for
  narrowband/telephone audio upsampled to 16 kHz).
  cps         : transcript characters (no spaces) per second of ACTIVE audio; outliers point to
                audio/transcript mismatch.
Scenario (Read / Extempore / Conversation) is joined from data/manifests/hi_indicvoices.jsonl.
Output: data/iv_quality_v2.jsonl (v1 output data/iv_quality.jsonl kept) (one line per clip). Usage:
  OMP_NUM_THREADS=1 .venv310gpu/Scripts/python scripts/iv_quality_score.py
"""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR, FRAME, HOP = 16000, 400, 160


def score(x):
    x = x.astype(np.float32) / 32768.0
    n = 1 + max(0, (len(x) - FRAME) // HOP)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[np.minimum(idx, len(x) - 1)]
    fr = fr - fr.mean(axis=1, keepdims=True)
    e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    live = e > -85.0
    dsil = float(1 - live.mean())
    if live.sum() < 10:
        return 0.0, 0.0, -100.0, dsil, 0.0
    el = e[live]
    floor, top = np.percentile(el, 10), np.percentile(el, 95)
    speech = fr[e > floor + 10]
    if len(speech):
        spec = np.abs(np.fft.rfft(speech * np.hanning(FRAME), axis=1)) ** 2
        hf = float(spec[:, FRAME * 4000 // SR:].sum() / (spec.sum() + 1e-12))
    else:
        hf = 0.0
    return float(top - floor), float((e > floor + 10).mean()), float(floor), dsil, hf


def main():
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    scen = {}
    for line in open(ROOT / "data/manifests/hi_indicvoices.jsonl", encoding="utf-8"):
        r = json.loads(line)
        scen[r["id"]] = r.get("scenario")
    pcm = np.memmap(d / "v1_train.pcm", dtype="<i2", mode="r")
    out = ROOT / "data/iv_quality_v2.jsonl"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    k = 0
    with open(out, "w", encoding="utf-8") as f:
        for line in open(d / "v1_train.jsonl", encoding="utf-8"):
            it = json.loads(line)
            if it["source"] != "hi_indicvoices":
                continue
            snr, act, floor, dsil, hf = score(np.asarray(pcm[it["offset"]: it["offset"] + it["n"]]))
            dur = it["n"] / SR
            chars = len(it["text"].replace(" ", ""))
            f.write(json.dumps({"id": it["id"], "group": it["group"], "scenario": scen.get(it["id"]),
                                "dur": round(dur, 3), "chars": chars, "snr_db": round(snr, 2),
                                "active_frac": round(act, 3), "floor_dbfs": round(floor, 2), "dsil_frac": round(dsil, 3), "hf_ratio": round(hf, 4),
                                "cps": round(chars / max(dur * act, 0.1), 2)}, ensure_ascii=False) + "\n")
            k += 1
            if k % 10000 == 0:
                print(k, flush=True)
    print("done", k)


if __name__ == "__main__":
    main()
