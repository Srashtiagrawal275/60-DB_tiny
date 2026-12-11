"""Phase 2: build a JSONL manifest for one downloaded source (read-only on raw data).

For every row: decode audio once, measure duration / sample rate / channels /
peak / RMS / clipping, hash the audio bytes, record transcript and provenance.
Output: data/manifests/<source>.jsonl  (one JSON object per clip)

Usage: .venv/Scripts/python scripts/phase2_build_manifest.py <source_key>
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import dedup_key  # noqa: E402


def group_of(key, row, parquet_file=None):
    """Leakage-control unit: speaker where the dataset has speaker IDs, else recording/course/shard.
    The prefix names the ID space, so IDs from different datasets never collide."""
    if key in ("en_peoples_speech", "en_peoples_speech_v1"):
        # train ids: "<item>_SLASH_<file>_DOT_mp3_00003.flac"; val/test ids:
        # "<item>/<item>/<file>_DOT_flac_00066.flac". <item> = source recording (archive.org item).
        return "ps:" + row["id"].replace("_SLASH_", "/").split("/", 1)[0]
    if key in ("hien_mucs", "hien_mucs_v1"):
        return "spk:" + str(row["speaker_id"])
    if key in ("hi_shrutilipi", "hi_shrutilipi_v1", "hi_shrutilipi_v2"):
        return "shard:" + str(parquet_file)
    if key in ("hi_indicvoices", "hi_indicvoices_extra"):
        return "iv-spk:" + str(row["speaker_id"])
    if key == "hi_kathbath":
        return "kb-spk:" + str(row["speaker_id"])
    if key == "hi_lahaja":
        return "lh-spk:" + str(row["sp_id"])
    if key == "en_nptel":
        return "nptel-course:" + str(row["course_id"])   # one lecturer per course
    if key == "en_svarah":
        return None                                       # no speaker IDs in the release
    return None


# Extra per-row metadata kept in the manifest (used by the V1 split filters).
EXTRA_FIELDS = {"en_nptel": ["alignment_score", "video_id"], "hi_indicvoices": ["scenario"], "hi_indicvoices_extra": ["scenario"],
                "hi_lahaja": ["scenario"]}


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def measure(audio_bytes):
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    ch = data.shape[1]
    mono = data.mean(axis=1)
    n = len(mono)
    peak = float(np.abs(mono).max()) if n else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if n else 0.0
    clip_frac = float(np.mean(np.abs(mono) >= 0.999)) if n else 0.0
    info = sf.info(io.BytesIO(audio_bytes))
    return {"sr": sr, "channels": ch, "duration": n / sr if sr else 0.0,
            "peak": round(peak, 5), "rms_dbfs": round(float(20 * np.log10(rms + 1e-12)), 2),
            "clip_frac": round(clip_frac, 6), "format": info.format, "subtype": info.subtype}


def main():
    key = sys.argv[1]
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    src = cfg["sources"][key]
    raw = Path(cfg["data_root"]) / "raw" / key
    rec_path = raw / "_download_record.json"
    if rec_path.exists():
        rec = json.load(open(rec_path, encoding="utf-8"))
    else:  # download interrupted before the record was written: use the saved plan
        plan = json.load(open(ROOT / "experiments/phase2_logs/download_plan.json", encoding="utf-8"))
        rec = {"repo_id": src["repo_id"], "revision": src["revision"], "planned": plan[key]}
    # Use every PLANNED file that is complete on disk (an earlier run may have fetched
    # more than the latest run recorded). Partial downloads live in .cache as *.incomplete
    # and are never at the final path, so existence means complete.
    planned = rec.get("planned") or {sp: [f["file"] for f in fs] for sp, fs in rec["splits"].items()}
    use = {sp: [f for f in fs if (raw / f).exists()] for sp, fs in planned.items()}
    def subset_info(f):  # row-group subset of the original file (reduced pilot), if any
        p = raw / (f + ".SUBSET.json")
        return json.load(open(p, encoding="utf-8")) if p.exists() else None

    files_used = {sp: [{"file": f, "bytes": (raw / f).stat().st_size, "sha256": sha256(raw / f),
                        "subset": subset_info(f)} for f in fs] for sp, fs in use.items()}
    out = ROOT / cfg["manifests_dir"] / f"{key}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    tcol = src["text_column"]
    acol = src.get("audio_column", "audio")
    n_ok = n_err = 0
    with open(out, "w", encoding="utf-8") as fo:
        for split, files in files_used.items():
            for fmeta in files:
                pf = pq.ParquetFile(raw / fmeta["file"])
                row_idx = 0
                for batch in pf.iter_batches(batch_size=256):
                    for row in batch.to_pylist():
                        audio = row[acol]
                        ab = audio.get("bytes") if isinstance(audio, dict) else None
                        text = row.get(tcol) or ""
                        ex = {"id": f"{key}:{fmeta['file']}:{row_idx}",
                              "source": key, "language": src["language"],
                              "source_split": split, "parquet": fmeta["file"], "row": row_idx,
                              "orig_id": row.get("id") or row.get("segment_id")
                              or (audio.get("path") if isinstance(audio, dict) else None),
                              "group": group_of(key, row, fmeta["file"]), "text": text,
                              "text_key": dedup_key(text)}
                        for f in EXTRA_FIELDS.get(key, []):
                            ex[f] = row.get(f)
                        try:
                            ex.update(measure(ab))
                            ex["audio_sha1"] = hashlib.sha1(ab).hexdigest()
                            n_ok += 1
                        except Exception as e:  # corrupt / undecodable audio
                            ex["decode_error"] = f"{type(e).__name__}: {e}"[:200]
                            n_err += 1
                        fo.write(json.dumps(ex, ensure_ascii=False) + "\n")
                        row_idx += 1
                print(f"[{key}] {split} {fmeta['file']}: {row_idx} rows", flush=True)
    (out.parent / f"{key}.files.json").write_text(json.dumps(
        {"repo_id": rec["repo_id"], "revision": rec["revision"], "files_used": files_used,
         "planned_not_yet_downloaded": {sp: [f for f in planned[sp] if f not in use[sp]] for sp in planned}},
        indent=1), encoding="utf-8")
    print(f"[{key}] manifest -> {out}  ok={n_ok} decode_errors={n_err}")


if __name__ == "__main__":
    main()
