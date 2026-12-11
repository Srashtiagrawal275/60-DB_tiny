"""Phase 3: decode a split ONCE into a packed int16 PCM file + JSONL index for fast training I/O.

Training reads <data_root>/packed/<name>.pcm with numpy.memmap (no parquet/pyarrow, no audio
decoding in the training loop). Each index line: id, language, source, group, raw text,
normalized text, sample offset, number of samples.

Input is a JSONL list of manifest rows (e.g. data/splits/train.jsonl). Audio is read from the
raw parquet files named in each row, decoded with soundfile, mixed to mono, and resampled to
16 kHz with soxr only if needed (all current sources are already 16 kHz).

Usage (main .venv, needs pyarrow): .venv/Scripts/python scripts/phase3_pack_audio.py <rows.jsonl> <name>
"""
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import NORMALIZATION_VERSION, normalize_for_asr  # noqa: E402

SR = 16000


def decode(b):
    wav, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        import soxr
        wav = soxr.resample(wav, sr, SR, quality="HQ").astype(np.float32)
    return wav


def main():
    rows_path, name = Path(sys.argv[1]), sys.argv[2]
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    raw = Path(cfg["data_root"]) / "raw"
    out_dir = Path(cfg["data_root"]) / "packed"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")]
    by_file = defaultdict(list)
    for r in rows:
        by_file[(r["source"], r["parquet"])].append(r)
    acol = {k: v.get("audio_column", "audio") for k, v in cfg["sources"].items()}
    tmp_pcm, tmp_idx = out_dir / f"{name}.pcm.tmp", out_dir / f"{name}.jsonl.tmp"
    offset, n_done, peak_clip = 0, 0, 0
    with open(tmp_pcm, "wb") as fp, open(tmp_idx, "w", encoding="utf-8") as fi:
        for (src, pfile), rs in sorted(by_file.items()):
            want = {r["row"]: r for r in rs}
            pf = pq.ParquetFile(raw / src / pfile)
            row_idx = 0
            for batch in pf.iter_batches(batch_size=200, columns=[acol[src]]):
                for a in batch.column(0).to_pylist():
                    r = want.get(row_idx)
                    row_idx += 1
                    if r is None:
                        continue
                    wav = decode(a["bytes"])
                    peak_clip += int(np.abs(wav).max() > 1.0)
                    pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
                    fp.write(pcm.tobytes())
                    fi.write(json.dumps({
                        "id": r["id"], "language": r["language"], "source": src, "group": r["group"],
                        "raw_text": r["text"], "text": normalize_for_asr(r["text"]),
                        "offset": offset, "n": int(len(pcm))}, ensure_ascii=False) + "\n")
                    offset += len(pcm)
                    n_done += 1
            missing = set(want) - set(range(row_idx))
            if missing:
                raise RuntimeError(f"{pfile}: rows not found: {sorted(missing)[:5]}")
            print(f"[{name}] {src} {pfile}: {len(rs)} clips", flush=True)
    tmp_pcm.replace(out_dir / f"{name}.pcm")
    tmp_idx.replace(out_dir / f"{name}.jsonl")
    meta = {"name": name, "rows_from": str(rows_path), "clips": n_done, "hours": round(offset / SR / 3600, 3),
            "sample_rate": SR, "dtype": "int16 little-endian", "text_normalization": NORMALIZATION_VERSION,
            "clips_with_float_peak_over_1": peak_clip}
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
