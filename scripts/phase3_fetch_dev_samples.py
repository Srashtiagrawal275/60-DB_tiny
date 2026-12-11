"""Fetch small DEVELOPMENT samples (training split only) for pipeline/model building.

Reads only the first parquet row group(s) of one planned TRAIN file per source via
HTTP range requests (no full-file download). Rows are stored unchanged.
MUCS clips from official-test speakers are excluded (test speakers read from the
local test files). Output: <data_root>/dev_samples/<source>.parquet + .json provenance.

These samples are a subset of the training data and are used only for code
development, unit tests and the tiny-batch overfit test. They are NOT an evaluation set.

Usage: .venv/Scripts/python scripts/phase3_fetch_dev_samples.py [min_clips_per_source]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import yaml  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from huggingface_hub import HfFileSystem  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEV_FILES = {  # first planned TRAIN file of each source (see configs/data.yaml)
    "hien_mucs": "data/train-00000-of-00023.parquet",
    "hi_shrutilipi": "hindi/train-00001-of-00196.parquet",
    "en_peoples_speech": "clean/train-00119-of-00804.parquet",
}


def mucs_test_speakers(raw):
    spk = set()
    for f in sorted((raw / "hien_mucs" / "data").glob("test-*.parquet")):
        spk |= set(pq.read_table(f, columns=["speaker_id"]).column(0).to_pylist())
    return spk


def fetch(fs, src, key, fname, min_clips, out_dir, exclude_spk, local=None):
    path = f"datasets/{src['repo_id']}@{src['revision']}/{fname}"
    for attempt in range(20):
        try:
            # Prefer the complete local copy if the main downloader already fetched it.
            opener = (open(local, "rb") if local is not None and local.exists()
                      else fs.open(path, "rb", block_size=8 * 2**20))
            with opener as fh:
                pf = pq.ParquetFile(fh)
                tables, n, rg = [], 0, 0
                while n < min_clips and rg < pf.metadata.num_row_groups:
                    t = pf.read_row_group(rg)
                    if exclude_spk and "speaker_id" in t.column_names:
                        keep = [s not in exclude_spk for s in t.column("speaker_id").to_pylist()]
                        t = t.filter(pa.array(keep))
                    tables.append(t)
                    n += t.num_rows
                    rg += 1
                    print(f"[{key}] row group {rg}: total {n} clips", flush=True)
                table = pa.concat_tables(tables)
            break
        except Exception as e:  # flaky network
            print(f"[{key}] retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(min(120, 10 * (attempt + 1)))
    else:
        raise RuntimeError(f"failed to fetch {key}")
    out = out_dir / f"{key}.parquet"
    pq.write_table(table, out)
    meta = {"source": key, "repo_id": src["repo_id"], "revision": src["revision"],
            "file": fname, "row_groups_read": rg, "clips": table.num_rows,
            "excluded_test_speakers": bool(exclude_spk),
            "purpose": "development only (training split subset); not for evaluation"}
    (out_dir / f"{key}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[{key}] saved {table.num_rows} clips -> {out}", flush=True)


def main():
    min_clips = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    raw = Path(cfg["data_root"]) / "raw"
    out_dir = Path(cfg["data_root"]) / "dev_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    test_spk = mucs_test_speakers(raw)
    print(f"MUCS test speakers excluded: {len(test_spk)}", flush=True)
    for key, fname in DEV_FILES.items():
        if (out_dir / f"{key}.parquet").exists():
            print(f"[{key}] already present, skipping", flush=True)
            continue
        fetch(fs, cfg["sources"][key], key, fname, min_clips, out_dir,
              test_spk if key == "hien_mucs" else None, local=raw / key / fname)


if __name__ == "__main__":
    main()
