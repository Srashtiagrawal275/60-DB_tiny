"""Phase 2: download pinned dataset files (parquet) to <data_root>/raw/<source>/.

Only files selected by configs/data.yaml are fetched. Existing files are skipped,
never overwritten. A download record (revision, files, sizes, sha256) is written
to <data_root>/raw/<source>/_download_record.json.

Usage: .venv/Scripts/python scripts/phase2_download.py [--max-per-split K] <source_key> [...]

--max-per-split K downloads only the first K files (sorted) of each split's planned list,
so a minimal download is an exact subset of the full plan. Re-running without the flag
later fetches the rest; files already present are skipped.
"""
import fnmatch
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

# The Xet transfer backend failed on this network ("error decoding response body");
# plain HTTP supports resume of partial downloads. Must be set before importing huggingface_hub.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import yaml
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def download_with_retry(repo_id, filename, rev, out, token, tries=40):
    """hf_hub_download with backoff; plain-HTTP transfers resume partial files."""
    for i in range(tries):
        try:
            return hf_hub_download(repo_id, filename, repo_type="dataset", revision=rev,
                                   local_dir=out, token=token)
        except Exception as e:  # network errors on a flaky connection
            wait = min(300, 15 * 2 ** i)
            print(f"  retry {i + 1}/{tries} for {filename} in {wait}s: {type(e).__name__}: {str(e)[:150]}",
                  flush=True)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {filename}")


def select_files(all_files, spec, seed):
    if "files" in spec:  # explicitly pinned list
        missing = [f for f in spec["files"] if f not in all_files]
        if missing:
            raise ValueError(f"pinned files not in repo: {missing}")
        return sorted(spec["files"])
    files = sorted(fnmatch.filter(all_files, spec["pattern"]))
    n = spec.get("sample_n")
    if n:
        files = sorted(random.Random(seed).sample(files, n))
    return files


def main():
    load_dotenv(ROOT / ".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_Token") or None
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    api = HfApi(token=token)
    args = sys.argv[1:]
    limit = None
    if args and args[0] == "--max-per-split":
        limit, args = int(args[1]), args[2:]
    for key in args:
        src = cfg["sources"][key]
        rev = src.get("revision") or api.dataset_info(src["repo_id"]).sha
        out = Path(cfg["data_root"]) / "raw" / key
        out.mkdir(parents=True, exist_ok=True)
        all_files = api.list_repo_files(src["repo_id"], repo_type="dataset", revision=rev)
        plan = {}
        if "partition" in src:
            # Shard-disjoint split for sources with only a train split and no speaker IDs:
            # one seeded sample of shards, assigned in order to test / validation / train.
            part = src["partition"]
            pool = sorted(fnmatch.filter(all_files, part["pattern"]))
            counts = part["counts"]
            picked = random.Random(cfg["seed"]).sample(pool, sum(counts.values()))
            i = 0
            for split in ("test", "validation", "train"):
                plan[split] = sorted(picked[i:i + counts.get(split, 0)])
                i += counts.get(split, 0)
        else:
            # small held-out files first so the pipeline can be tested early
            for split in ("test", "validation", "train"):
                if split in src:
                    plan[split] = select_files(all_files, src[split], cfg["seed"])
        record = {"repo_id": src["repo_id"], "revision": rev, "license": src["license"],
                  "seed": cfg["seed"], "planned": plan, "max_per_split": limit, "splits": {}}
        for split, files in plan.items():
            record["splits"][split] = []
            for f in (files[:limit] if limit else files):
                print(f"[{key}] {split}: {f}", flush=True)
                p = download_with_retry(src["repo_id"], f, rev, out, token)
                record["splits"][split].append(
                    {"file": f, "bytes": os.path.getsize(p), "sha256": sha256(p)})
        rec_path = out / "_download_record.json"
        rec_path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"[{key}] done -> {rec_path}", flush=True)


if __name__ == "__main__":
    main()
