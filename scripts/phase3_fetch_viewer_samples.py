"""Fetch a FEW development clips per source via the Hugging Face dataset-viewer API.

For very slow networks: downloads only N individual clips (a few hundred KB each) instead of
whole parquet row groups. Rows come from the start of the official TRAIN split (shard 00000),
which is not one of our test/validation files, so nothing held out is touched.

The viewer serves audio as converted files (format recorded in provenance); this is fine for
a pipeline smoke test but these clips are NOT used for real training or evaluation.
Output: <data_root>/dev_samples/<source>/index.jsonl + audio files, read by src/data/dev_samples.py.

Usage: .venv/Scripts/python scripts/phase3_fetch_viewer_samples.py [n_clips] [max_seconds]
"""
import json
import os
import sys
import time
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
API = "https://datasets-server.huggingface.co/rows"
# source -> (viewer config, viewer split, audio column, text column)
VIEWER = {
    "hi_shrutilipi": ("hindi", "train", "audio_filepath", "text"),
    "en_peoples_speech": ("clean", "train", "audio", "text"),
}


def get(url, headers=None, params=None, tries=12):
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=120)
            r.raise_for_status()
            return r
        except Exception as e:  # flaky network
            print(f"  retry {i + 1}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            time.sleep(min(60, 5 * (i + 1)))
    raise RuntimeError(f"failed: {url.split('?')[0]}")


def main():
    n_clips = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    max_s = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
    load_dotenv(ROOT / ".env")
    auth = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    base = Path(cfg["data_root"]) / "dev_samples"
    for key, (vcfg, vsplit, acol, tcol) in VIEWER.items():
        out = base / key
        if (out / "index.jsonl").exists():
            print(f"[{key}] already present, skipping")
            continue
        repo = cfg["sources"][key]["repo_id"]
        rows = get(API, auth, dict(dataset=repo, config=vcfg, split=vsplit, offset=0, length=40)).json()["rows"]
        picked = []
        for r in rows:  # short clips with non-empty text, in dataset order
            row = r["row"]
            text = (row.get(tcol) or "").strip()
            dur = row.get("duration")
            if text and (dur is None or dur <= max_s):
                picked.append((r["row_idx"], row))
            if len(picked) == n_clips:
                break
        out.mkdir(parents=True, exist_ok=True)
        lines = []
        for i, (row_idx, row) in enumerate(picked):
            audio = row[acol][0]  # [{"src": signed URL, "type": "audio/wav"}]
            ext = {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/flac": "flac"}.get(audio["type"], "audio")
            f = f"{i:05d}.{ext}"
            (out / f).write_bytes(get(audio["src"]).content)
            lines.append({"row": i, "file": f, "text": row[tcol], "viewer_row_idx": row_idx,
                          "orig_id": row.get("id"), "audio_type": audio["type"]})
            print(f"[{key}] clip {i + 1}/{len(picked)}: {(out / f).stat().st_size // 1024} KB", flush=True)
        with open(out / "index.jsonl", "w", encoding="utf-8") as fo:
            for line in lines:
                fo.write(json.dumps(line, ensure_ascii=False) + "\n")
        (base / f"{key}.viewer.json").write_text(json.dumps(
            {"source": key, "repo_id": repo, "viewer_config": vcfg, "viewer_split": vsplit,
             "rows": [line["viewer_row_idx"] for line in lines], "clips": len(lines),
             "note": "dataset-viewer converted audio; development smoke test only"}, indent=1),
            encoding="utf-8")
        print(f"[{key}] saved {len(lines)} clips -> {out}", flush=True)


if __name__ == "__main__":
    main()
