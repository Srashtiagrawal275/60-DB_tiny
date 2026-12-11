"""Phase 2: slow-network downloader for the pinned pilot files.

Downloads the files listed in experiments/phase2_logs/manual_download_list.json that are not
yet in <data_root>/raw/<source>/, one at a time in priority order (test, validation, train).
Each file is streamed to "<file>.part" and resumed with HTTP Range requests after every
network error, retrying indefinitely. A file is moved to its final path only after its
SHA-256 matches the value published by Hugging Face, so a final path always means complete.

Usage: .venv/Scripts/python scripts/phase2_fetch_resumable.py [source_key or repo file ...]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ORDER = {"test": 0, "validation": 1, "train": 2}
CHUNK = 1 << 20


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(url, part: Path, total: int, headers):
    """Stream url into part, resuming from its current size.

    Returns True when part has total bytes, False if the signed URL has expired (re-resolve)."""
    attempt = 0
    last_log = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= total:
            return True
        try:
            r = requests.get(url, headers={**headers, "Range": f"bytes={have}-"}, stream=True,
                             timeout=(30, 90))
            if r.status_code in (401, 403, 410):  # signed CDN URL expired
                return False
            if r.status_code not in (200, 206):
                raise IOError(f"HTTP {r.status_code}")
            if r.status_code == 200 and have:  # server ignored Range: restart cleanly
                have = 0
                part.unlink()
            t0, got = time.time(), 0
            with open(part, "ab") as f:
                for chunk in r.iter_content(CHUNK):
                    f.write(chunk)
                    got += len(chunk)
                    if have + got - last_log >= 25 * CHUNK:
                        last_log = have + got
                        rate = got / max(time.time() - t0, 1e-3) / 1024
                        print(f"    {(have + got) / 2**20:7.1f} / {total / 2**20:.1f} MB  ({rate:.0f} KB/s)",
                              flush=True)
            attempt = 0
        except Exception as e:  # dropped connection, DNS failure, timeout: resume
            attempt += 1
            wait = min(120, 5 * attempt)
            print(f"    network error ({type(e).__name__}); resume in {wait}s", flush=True)
            time.sleep(wait)


def main():
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    raw = Path(cfg["data_root"]) / "raw"
    rows = json.load(open(ROOT / "experiments/phase2_logs/manual_download_list.json", encoding="utf-8"))
    only = set(sys.argv[1:])
    todo = [r for r in rows if (not only or r["source"] in only or r["file"] in only) and not (raw / r["source"] / r["file"]).exists()]
    todo.sort(key=lambda r: (ORDER[r["split"]], r["source"], r["file"]))
    auth = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
    print(f"{len(todo)} files, {sum(r['mb'] for r in todo)} MB to fetch", flush=True)
    for i, r in enumerate(todo, 1):
        final = raw / r["source"] / r["file"]
        part = final.with_name(final.name + ".part")
        final.parent.mkdir(parents=True, exist_ok=True)
        # The resolve URL redirects to a signed CDN URL; resolve it once per attempt cycle so an
        # expired signature is refreshed (requests drops the auth header on the cross-host redirect).
        print(f"[{i}/{len(todo)}] {r['source']} {r['split']} {r['file']} ({r['mb']} MB)", flush=True)
        while True:
            head = None
            while head is None:
                try:
                    head = requests.head(r["url"], headers=auth, allow_redirects=True, timeout=60)
                    head.raise_for_status()
                except Exception as e:
                    print(f"    resolve failed ({type(e).__name__}); retry in 30s", flush=True)
                    head = None
                    time.sleep(30)
            total = int(head.headers.get("Content-Length") or 0) or r["mb"] * 2**20
            if not fetch(head.url, part, total, {}):
                print("    download link expired; getting a fresh one", flush=True)
                continue
            digest = sha256(part)
            if digest == r["sha256"]:
                part.rename(final)
                print(f"    OK sha256 verified -> {final}", flush=True)
                break
            print("    sha256 MISMATCH: discarding partial file and downloading again", flush=True)
            part.unlink()
    print("all done", flush=True)


if __name__ == "__main__":
    main()
