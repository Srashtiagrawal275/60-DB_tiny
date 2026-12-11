"""D9 (owner-approved 2026-12-10): build the Common Voice HINDI probe set - evaluation only, never training.

Reads the verified official archive (D:/STT-60db-data/raw/hi_cv27_archive/*.tar.gz) without extracting it to disk.
Filters = the English CV selection: validated.tsv rows, up_votes >= 2, down_votes == 0, 1 s <= duration <= 15 s,
at most 120 s per speaker (clips taken in archive order). Audio: soundfile decode, mean to mono, soxr HQ to 16 kHz,
int16 (identical to scripts/d6_cv_pack.py). Transcript: tn-v1 normalize_for_asr.
Writes NEW files only: <packed>/v1_cv27_hi_probe.{pcm,jsonl,meta.json} and data/d9/{summary.json,rejections.json}
"""
import csv
import io
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import normalize_for_asr  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SR, NAME, CAP_S = 16000, "v1_cv27_hi_probe", 120.0
csv.field_size_limit(1 << 30)


def lines(fobj):
    rest = b""
    while c := fobj.read(1 << 20):
        rest += c
        *ls, rest = rest.split(b"\n")
        for l in ls:
            yield l.decode("utf-8").rstrip("\r")
    if rest:
        yield rest.decode("utf-8").rstrip("\r")


def main():
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    arc = next(Path("D:/STT-60db-data/raw/hi_cv27_archive").glob("*.tar.gz"))
    out_d = ROOT / "data/d9"
    for p in [packed / f"{NAME}{e}" for e in (".pcm", ".jsonl", ".meta.json")] + [out_d]:
        assert not p.exists(), f"{p} exists; refusing to overwrite"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    # pass 1: metadata
    dur, rows = {}, []
    with tarfile.open(arc, "r:gz") as tf:
        for m in tf:
            n = m.name.rsplit("/", 1)[-1]
            if n == "clip_durations.tsv":
                it = lines(tf.extractfile(m)); next(it)
                for l in it:
                    if l:
                        c, d = l.split("\t")[:2]; dur[c] = int(float(d))
            elif n == "validated.tsv":
                rows = list(csv.DictReader(lines(tf.extractfile(m)), delimiter="\t", quoting=csv.QUOTE_NONE))
    rej, keep, spk = Counter(), {}, defaultdict(float)
    for r in rows:
        up, dn, d = int(r["up_votes"] or 0), int(r["down_votes"] or 0), dur.get(r["path"])
        text = normalize_for_asr(r["sentence"])
        why = ("down_votes>0" if dn > 0 else "up_votes<2" if up < 2 else "no_duration" if d is None else
               "dur<1s" if d < 1000 else "dur>15s" if d > 15000 else "empty_text" if not text else "")
        if why:
            rej[why] += 1; continue
        if spk[r["client_id"]] + d / 1000 > CAP_S:
            rej["speaker_cap"] += 1; continue
        spk[r["client_id"]] += d / 1000
        keep[r["path"]] = {"r": r, "text": text}
    # pass 2: audio, in archive order
    out_d.mkdir(parents=True)
    off, items, srs = 0, [], Counter()
    with tarfile.open(arc, "r:gz") as tf, open(packed / f"{NAME}.pcm.tmp", "wb") as fp:
        for m in tf:
            n = m.name.rsplit("/", 1)[-1]
            if n not in keep:
                continue
            wav, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1); srs[sr] += 1
            if sr != SR:
                wav = soxr.resample(wav, sr, SR, quality="HQ").astype(np.float32)
            pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
            fp.write(pcm.tobytes())
            r, t = keep[n]["r"], keep[n]["text"]
            items.append({"id": f"hi_cv27:{n}", "language": "hi", "source": "hi_cv27", "group": f"cv-speaker:{r['client_id']}",
                          "raw_text": r["sentence"], "text": t, "offset": off, "n": int(len(pcm)),
                          "gender": r.get("gender") or "unknown", "unk": tok.encode(t).count(1)})
            off += len(pcm)
    (packed / f"{NAME}.pcm.tmp").replace(packed / f"{NAME}.pcm")
    with open(packed / f"{NAME}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summ = {"archive": arc.name, "validated_rows": len(rows), "selected_clips": len(items),
            "hours": round(off / SR / 3600, 3), "speakers": len({i["group"] for i in items}),
            "gender_clips": dict(Counter(i["gender"] for i in items)), "source_sample_rates": dict(srs),
            "rejections": dict(rej), "clips_with_unk": sum(i["unk"] > 0 for i in items),
            "purpose": "D9 probe - evaluation only, never training"}
    (packed / f"{NAME}.meta.json").write_text(json.dumps({"name": NAME, "sample_rate": SR, "dtype": "int16 little-endian",
        "text_normalization": "tn-v1", "script": "scripts/d9_cv_hindi_prepare.py", **summ}, indent=1), encoding="utf-8")
    (out_d / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
