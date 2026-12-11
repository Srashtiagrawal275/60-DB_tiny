"""V2 packer (owner-approved 2026-12-11, "prepare them according to our need"). Writes NEW packed sets on C: only
(C:/STT-60db-data-c/packed/<name>.{pcm,jsonl,meta.json,rejected.jsonl}); refuses to overwrite; never writes D:.

Audio: decode (soundfile), mean to mono, soxr HQ to 16 kHz, int16 = clip(round(x * 32767)) - the existing pipeline.
Text: tn-v1 normalize_for_asr after the D6 curly-apostrophe pre-step; codepoint tokenizer cp_test4_v1.
Per-clip quality rules (same for every source; rejected clips are listed with the reason):
  duration 1-20 s; no digits / characters outside the source script / unknown tokens; clipping <= 0.1 % of samples;
  speaking rate on active speech 6-25 chars/s (audio-transcript mismatch guard); CTC frames >= needed labels at 4x.

Modes:
  --stream NAME           framed records from scripts/cv21_export_stream.py on stdin (CV v21 India English)
  --nisp-en NAME          NISP English (C:/STT-60db-data-c/raw/nisp): every WAV with a transcript line;
                          item field nisp_split = train|test from NISP's own speaker lists
  --cv-hi NAME            CV 27.0 Hindi clips extracted on 2026-12-11 (rows.tsv decision == selected), <= CAP s/speaker
"""
import argparse, io, json, re, struct, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, soundfile as sf, soxr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import normalize_for_asr  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

OUT = Path("C:/STT-60db-data-c/packed")
SR = 16000
tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
LAT = re.compile(r"[^a-z' ]")
DEV = re.compile(r"[^\u0900-\u097fa-z' ]")  # Hindi text may contain English words in Latin (code-mixing; as MUCS)


def norm(s):
    return normalize_for_asr((s or "").replace("\u2019", "'").replace("\u2018", "'"))


def to16k(x, sr):
    if x.ndim == 2: x = x.mean(1)
    x = x.astype(np.float32)
    if sr != SR: x = soxr.resample(x, sr, SR, quality="HQ").astype(np.float32)
    return np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")


def ctc_frames(n):
    f = 0 if n < 400 else (n - 400) // 160 + 1
    for _ in range(2): f = 0 if f <= 0 else (f - 1) // 2 + 1
    return f


def qc(pcm, text, script):
    n = len(pcm); d = n / SR
    if not 1.0 <= d <= 20.0: return "duration"
    if not text.strip(): return "empty_text"
    if any(c.isdigit() for c in text) or (LAT if script == "latin" else DEV).search(text): return "text_chars"
    ids = tok.encode(text)
    if 1 in ids: return "unknown_token"
    x = pcm.astype(np.float32) / 32768
    if (np.abs(x) > 0.999).mean() > 0.001: return "clipping"
    fr = 320; m = n // fr
    e = 10 * np.log10(np.maximum((x[:m * fr].reshape(m, fr) ** 2).mean(1), 1e-12))
    act_s = (e > e.max() - 35).sum() * fr / SR
    cps = len(text.replace(" ", "")) / max(act_s, 0.1)
    if not 6.0 <= cps <= 25.0: return "speaking_rate"
    need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
    if ctc_frames(n) < need: return "ctc_infeasible"
    return None


class Writer:
    def __init__(self, name, script):
        self.name, self.script = name, script
        OUT.mkdir(parents=True, exist_ok=True)
        for e in (".pcm", ".jsonl", ".meta.json", ".rejected.jsonl"):
            assert not (OUT / f"{name}{e}").exists(), f"{OUT / (name + e)} exists; refusing to overwrite"
        self.pcm = open(OUT / f"{name}.pcm", "wb"); self.js = open(OUT / f"{name}.jsonl", "w", encoding="utf-8")
        self.rej = open(OUT / f"{name}.rejected.jsonl", "w", encoding="utf-8")
        self.off = 0; self.n = 0; self.why = Counter(); self.spk = set(); self.t0 = time.time()

    def add(self, item, pcm):
        r = qc(pcm, item["text"], self.script)
        if r:
            self.why[r] += 1
            self.rej.write(json.dumps({"id": item["id"], "reason": r, "sec": round(len(pcm) / SR, 2)}, ensure_ascii=False) + "\n")
            return
        self.pcm.write(pcm.tobytes())
        self.js.write(json.dumps({**item, "offset": self.off, "n": len(pcm)}, ensure_ascii=False) + "\n")
        self.off += len(pcm); self.n += 1; self.spk.add(item["group"])
        if self.n % 5000 == 0:
            print(f"  {self.name}: {self.n} clips, {self.off/SR/3600:.2f} h, {(time.time()-self.t0)/60:.1f} min", flush=True)

    def close(self, extra):
        for f in (self.pcm, self.js, self.rej): f.close()
        meta = {"name": self.name, "clips": self.n, "hours": round(self.off / SR / 3600, 4), "speakers": len(self.spk),
                "rejected": dict(self.why), "sample_rate": SR, "dtype": "int16 little-endian", "index_only": False,
                "text_normalization": "tn-v1 (+CV apostrophe pre-step)", "resampler": "soxr HQ", "script": "scripts/v2_pack.py",
                "created": time.strftime("%Y-%m-%d %H:%M"), **extra}
        (OUT / f"{self.name}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(meta, ensure_ascii=False), flush=True)


def read_exact(f, k):
    b = f.read(k)
    if len(b) < k: raise EOFError
    return b


def mode_stream(name):
    w = Writer(name, "latin"); src = sys.stdin.buffer; seen = 0
    while True:
        try:
            meta = json.loads(read_exact(src, struct.unpack("<I", read_exact(src, 4))[0]))
            audio = read_exact(src, struct.unpack("<I", read_exact(src, 4))[0])
        except EOFError:
            break
        seen += 1
        x, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        meta["sr_in"] = sr
        w.add(meta, to16k(x, sr))
    w.close({"source": "HF Nishanth0408/commonvoice-indian_accent (CV v21 English, India accent), CC0",
             "selection": "scripts/cv21_investigate.py + cv21_export_stream.py", "records_received": seen})


def mode_nisp_en(name):
    B = Path("C:/STT-60db-data-c/raw/nisp")
    tx = {}
    for f in (B / "meta").rglob("*_Eng_*.txt"):
        for l in open(f, encoding="utf-8", errors="replace"):
            m = re.match(r"\s*item(\d+)\s+(.*)", l)
            if m: tx[(f.stem, int(m.group(1)))] = m.group(2).strip()
    split = {}
    for s in ("train", "test"):
        for line in open(B / "meta" / f"{s}_spkrID", encoding="utf-8"):
            if line.strip(): split[line.strip().split("_")[0] + "_" + line.strip().split("_")[1]] = s
    info = {l.split()[0]: l.split() for l in open(B / "meta/total_spkrinfo.list", encoding="utf-8") if l.strip() and not l.startswith("Speaker")}
    w = Writer(name, "latin"); miss = Counter()
    rows = [l.rstrip("\n").split("\t") for l in open(B / "files.tsv", encoding="utf-8")][1:]
    for g, fname, *_ in rows:
        if "/English_" not in g: continue
        m = re.match(r"((\w+?)_(\d+))_Eng_([mf])_(\d+)\.wav$", fname)
        if not m: miss["bad_name_or_not_english"] += 1; continue
        spk, stem = m.group(1), f"{m.group(1)}_Eng_{m.group(4)}"
        raw = tx.get((stem, int(m.group(5))))
        if not raw: miss["no_transcript_line"] += 1; continue
        x, sr = sf.read(B / "wav16k" / g.split("/")[1] / fname, dtype="int16")
        assert sr == SR
        sp = info.get(spk, [])
        w.add({"id": f"nisp_en:{fname}", "language": "en", "source": "en_nisp", "group": f"nisp-speaker:{spk}",
               "raw_text": raw, "text": norm(raw), "gender": {"m": "male", "f": "female"}[m.group(4)],
               "l1": sp[2] if len(sp) > 2 else None, "nisp_split": split.get(spk, "unknown"),
               "audio_src": f"C:/STT-60db-data-c/raw/nisp/wav16k/{g.split('/')[1]}/{fname}"}, x.astype("<i2"))
    w.close({"source": "NISP (github iiscleap/NISP-Dataset), CC BY 4.0; 48/44.1 kHz -> 16 kHz soxr HQ at download",
             "skipped_before_qc": dict(miss), "split_field": "nisp_split = NISP's own train/test speaker lists"})


def mode_cv_hi(name, cap):
    import csv, random
    B = Path("C:/STT-60db-data-c/raw/hi_cv27_full")
    csv.field_size_limit(1 << 30)
    rows = [r for r in csv.DictReader(open(B / "rows.tsv", encoding="utf-8"), delimiter="\t") if r["decision"] == "selected"]
    random.Random(0).shuffle(rows)
    used = defaultdict(float); sel = []; capped = 0
    for r in rows:
        d = int(r["duration_ms"]) / 1000
        if used[r["client_id"]] + d <= cap: used[r["client_id"]] += d; sel.append(r)
        else: capped += 1
    w = Writer(name, "devanagari")
    for r in sorted(sel, key=lambda r: r["path"]):
        x, sr = sf.read(B / "clips" / r["path"], dtype="float32", always_2d=True)
        w.add({"id": f"hi_cv27:{r['path']}", "language": "hi", "source": "hi_cv27", "group": f"cv-speaker:{r['client_id']}",
               "raw_text": r["sentence"], "text": norm(r["sentence"]), "gender": r.get("gender") or None,
               "in_d9_probe": r["in_d9_probe"] == "1", "mixed_script": bool(re.search("[a-z]", norm(r["sentence"]))), "audio_src": f"{B}/clips/{r['path']}"}, to16k(x, sr))
    w.close({"source": "Common Voice 27.0 Hindi (official archive on D:), CC0", "speaker_cap_s": cap, "speaker_capped_clips": capped})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream"); ap.add_argument("--nisp-en"); ap.add_argument("--cv-hi"); ap.add_argument("--cap", type=float, default=1200.0)
    a = ap.parse_args()
    if a.stream: mode_stream(a.stream)
    elif a.nisp_en: mode_nisp_en(a.nisp_en)
    elif a.cv_hi: mode_cv_hi(a.cv_hi, a.cap)
