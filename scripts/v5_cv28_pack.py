"""V5: check + convert the Common Voice 28.0 India-accent English clips (downloaded by scripts/v5_cv28_india.py).

Step 1 of 2 (needs soxr -> run with .venv310gpu):
  .venv310gpu/Scripts/python scripts/v5_cv28_pack.py
For every clip in experiments/v5/cv28_india/wanted.tsv:
  - file present?  decodes?  decoded duration within 0.15 s of CV's clip_durations value?
  - audio = existing pipeline (scripts/v2_pack.py to16k): soundfile decode, mean to mono, soxr HQ -> 16 kHz,
    int16 = clip(round(x * 32767))
  - text  = existing CV rule (scripts/v2_pack.py norm): curly apostrophes -> ', then normalize_for_asr
  - quality = the SAME two gates as the V5 Vaani prep (kaggle/v5_vaani_prep_kernel.py check_clip):
      score(): SNR >= 15 dB and speech activity >= 25 %      (scripts/iv_quality_score.py)
      qc():    1-20 s, text chars, no unknown token, clipping, speaking rate 6-25 chars/s, CTC feasible (v2_pack)
  - exact-audio duplicates (sha256 of the 16 kHz PCM) are dropped
Writes (never overwrites):
  D:/STT-60db-data/raw/en_cv28_india_v5/flac16k/<clip>.flac   accepted clips, 16 kHz int16 FLAC (lossless)
  experiments/v5/cv28_india/pack_rows.jsonl                   one row per wanted clip, with metrics + decision
  experiments/v5/cv28_india/pack_summary.json
Step 2 (parquet + HF upload) is a separate script run with .venv (pyarrow).
"""
import csv
import hashlib
import io
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments" / "v5" / "cv28_india"
RAW = Path("D:/STT-60db-data/raw/en_cv28_india_v5")
FLAC = RAW / "flac16k"
SR = 16000
FRAME, HOP = 400, 160
csv.field_size_limit(1 << 30)


def score(x):  # = kaggle/v5_vaani_prep_kernel.py score() = scripts/iv_quality_score.py score()
    x = x.astype(np.float32) / 32768.0
    n = 1 + max(0, (len(x) - FRAME) // HOP)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[np.minimum(idx, len(x) - 1)]
    fr = fr - fr.mean(axis=1, keepdims=True)
    e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    live = e > -85.0
    if live.sum() < 10:
        return 0.0, 0.0
    el = e[live]
    floor, top = np.percentile(el, 10), np.percentile(el, 95)
    return float(top - floor), float((e > floor + 10).mean())


def work(r):
    import scripts.v2_pack as P  # norm, to16k, qc (tokenizer cp_test4_v1)
    p = RAW / "clips" / r["path"]
    out = {"path": r["path"], "client_id": r["client_id"], "gender": r["gender"] or None, "age": r["age"] or None,
           "raw_text": r["sentence"], "cv_ms": int(r["duration_ms"])}
    if not p.exists():
        return {**out, "decision": "missing_file"}, None
    try:
        x, sr = sf.read(p, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        return {**out, "decision": "decode_error", "err": f"{type(e).__name__}: {e}"[:200]}, None
    pcm = P.to16k(x, sr)
    text = P.norm(r["sentence"])
    out.update(text=text, sr_in=sr, n=int(len(pcm)), dur_diff_s=round(len(pcm) / SR - int(r["duration_ms"]) / 1000, 3))
    snr, act = score(pcm)
    out.update(snr=round(snr, 2), act=round(act, 3))
    if abs(out["dur_diff_s"]) > 0.15:
        return {**out, "decision": "duration_mismatch"}, None
    if snr < 15.0:
        return {**out, "decision": "snr_below_15db"}, None
    if act < 0.25:
        return {**out, "decision": "speech_activity_below_25pct"}, None
    why = P.qc(pcm, text, "latin")
    if why:
        return {**out, "decision": why}, None
    out["sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
    buf = io.BytesIO()
    sf.write(buf, pcm, SR, format="FLAC", subtype="PCM_16")
    return {**out, "decision": "ok"}, buf.getvalue()


def test(k):
    """dry check on k clips already on disk: nothing written"""
    rows = [r for r in csv.DictReader(open(OUT / "wanted.tsv", encoding="utf-8"), delimiter="\t")
            if (RAW / "clips" / r["path"]).exists()][:k]
    with ProcessPoolExecutor(6) as ex:
        res = [o for o, _ in ex.map(work, rows, chunksize=16)]
    print(Counter(o["decision"] for o in res))
    for o in res[:5]:
        print({k: o.get(k) for k in ("path", "raw_text", "text", "sr_in", "dur_diff_s", "snr", "act", "decision")})


def main():
    rows = list(csv.DictReader(open(OUT / "wanted.tsv", encoding="utf-8"), delimiter="\t"))
    assert not (OUT / "pack_rows.jsonl").exists(), "pack_rows.jsonl exists; refusing to overwrite"
    FLAC.mkdir(parents=True, exist_ok=True)
    t0, res, seen_sha = time.time(), [], set()
    with ProcessPoolExecutor(6) as ex, open(OUT / "pack_rows.jsonl", "w", encoding="utf-8") as f:
        for i, (o, fl) in enumerate(ex.map(work, rows, chunksize=64), 1):
            if o["decision"] == "ok":
                if o["sha256"] in seen_sha:
                    o["decision"] = "duplicate_audio"
                else:
                    seen_sha.add(o["sha256"])
                    dst = FLAC / (o["path"][:-4] + ".flac")
                    assert not dst.exists(), f"{dst} exists"
                    dst.write_bytes(fl)
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
            res.append(o)
            if i % 2000 == 0:
                print(f"[{time.time() - t0:5.0f}s] {i}/{len(rows)}", flush=True)
    dec = Counter(o["decision"] for o in res)
    ok = [o for o in res if o["decision"] == "ok"]
    h = lambda L: round(sum(o["n"] for o in L) / SR / 3600, 2)  # noqa: E731
    g = defaultdict(list)
    for o in ok:
        g[o["gender"] or "unknown"].append(o)
    spk = Counter()
    for o in ok:
        spk[o["client_id"]] += o["n"]
    S = {"wanted": len(rows), "decisions": dict(dec.most_common()),
         "rejected_hours_by_reason": {k: round(sum(o["cv_ms"] for o in res if o["decision"] == k) / 3.6e6, 2)
                                      for k in dec if k != "ok"},
         "accepted": {"clips": len(ok), "hours": h(ok), "speakers": len(spk),
                      "max_minutes_one_speaker_this_set": round(max(spk.values(), default=0) / SR / 60, 1),
                      "hours_by_gender": {k: h(v) for k, v in sorted(g.items())},
                      "speakers_by_gender": {k: len({o["client_id"] for o in v}) for k, v in sorted(g.items())}},
         "duration_check": {"max_abs_diff_s_accepted": max((abs(o["dur_diff_s"]) for o in ok), default=0)},
         "input_sample_rates": dict(Counter(o.get("sr_in") for o in res if "sr_in" in o)),
         "rules": "audio=v2_pack.to16k (soxr HQ); text=v2_pack.norm; gates=Vaani-V5 score (SNR>=15, act>=0.25) + v2_pack.qc; "
                  "|decoded-CV duration|<=0.15 s; exact-PCM duplicates dropped",
         "seconds": round(time.time() - t0)}
    (OUT / "pack_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    test(int(sys.argv[2])) if sys.argv[1:2] == ["--test"] else main()
