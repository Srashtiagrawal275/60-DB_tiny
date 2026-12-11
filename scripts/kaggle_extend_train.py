"""Kaggle data preparation: rebuild the frozen pilot data, verify it, and EXTEND ONLY THE TRAINING SET.

The validation and test sets stay exactly the frozen pilot v2 sets (data/splits/val.jsonl, test.jsonl;
test checksum eacb191a...), so results remain comparable with every earlier run.

Steps
  1. Check the frozen test ids against data/splits/test_FROZEN.sha256.
  2. Download the parquet files behind the frozen TRAIN and VAL rows (row-group subsets are re-created
     with scripts/phase2_fetch_subset.py, which is deterministic), then verify EVERY frozen row's
     audio SHA-1 against the frozen split. Any mismatch aborts.
  3. Pick extra TRAINING shards per source (seeded; never a file used by any frozen split or listed as
     held-out in configs/data.yaml), download them, decode and measure every clip.
  4. Apply the same rules as scripts/phase2_make_splits.py to the new clips:
       quality filters (decode error, empty text, < 0.5 s, > 20 s, near-silent), speaking-rate filter,
       and leakage removal against val + test: same group (English show/series, Hinglish speaker),
       same audio (SHA-1), same long transcript (>= 25 chars); exact audio duplicates inside train dropped.
  5. Write <out>/train.jsonl (frozen train rows + new rows), <out>/val.jsonl (frozen, unchanged) and
     <out>/extend_summary.json.

Usage: python scripts/kaggle_extend_train.py --out data/splits_kaggle \
           --extra en_peoples_speech=6 hi_shrutilipi=7 hien_mucs=11
Needs HF_TOKEN in the environment (Shrutilipi is gated).
"""
import argparse
import fnmatch
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from phase2_download import download_with_retry, sha256  # noqa: E402
from phase2_build_manifest import group_of, measure  # noqa: E402
import phase2_make_splits as MS  # noqa: E402
from src.text.normalize import dedup_key  # noqa: E402

TRAIN_POOL = {"en_peoples_speech": "clean/train-*.parquet",
              "hi_shrutilipi": "hindi/train-*.parquet",
              "hien_mucs": "data/train-*.parquet"}


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def check_test_frozen(splits):
    test = read_jsonl(splits / "test.jsonl")
    got = hashlib.sha256("\n".join(e["id"] for e in test).encode("utf-8")).hexdigest()
    want = (splits / "test_FROZEN.sha256").read_text().split()[0]
    if got != want:
        raise SystemExit(f"frozen test ids changed: {got} != {want}")
    print(f"frozen test set OK ({len(test)} clips, sha256 {got[:12]}...)", flush=True)
    return test


def fetch_file(cfg, key, fname, token, subset_hours=None):
    src = cfg["sources"][key]
    raw = Path(cfg["data_root"]) / "raw" / key
    if (raw / fname).exists():
        return raw / fname
    if subset_hours:  # deterministic row-group subset, exactly as in the pilot
        subprocess.run([sys.executable, str(ROOT / "scripts/phase2_fetch_subset.py"), key, fname,
                        str(subset_hours)], check=True)
    else:
        download_with_retry(src["repo_id"], fname, src["revision"], raw, token)
    return raw / fname


def audio_hashes(cfg, key, path):
    """row index -> sha1 of the stored audio bytes (same definition as the manifest builder)."""
    acol = cfg["sources"][key].get("audio_column", "audio")
    out, i = {}, 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=[acol]):
        for a in batch.column(0).to_pylist():
            b = a.get("bytes") if isinstance(a, dict) else None
            out[i] = hashlib.sha1(b).hexdigest() if b else None
            i += 1
    return out


def rebuild_and_verify_frozen(cfg, rows, token):
    subsets = cfg.get("pilot", {}).get("subsets", {})
    by_file = defaultdict(list)
    for r in rows:
        by_file[(r["source"], r["parquet"])].append(r)
    for (key, fname), rs in sorted(by_file.items()):
        path = fetch_file(cfg, key, fname, token, subsets.get(key, {}).get(fname))
        h = audio_hashes(cfg, key, path)
        bad = [r["id"] for r in rs if h.get(r["row"]) != r["audio_sha1"]]
        if bad:
            raise SystemExit(f"{key} {fname}: {len(bad)} of {len(rs)} frozen clips do not match "
                             f"(first: {bad[:3]}). Stopping: the frozen split cannot be reproduced.")
        print(f"verified {key} {fname}: {len(rs)} frozen clips match", flush=True)


def pick_extra(cfg, api, key, n, exclude):
    src = cfg["sources"][key]
    files = api.list_repo_files(src["repo_id"], repo_type="dataset", revision=src["revision"])
    pool = sorted(f for f in fnmatch.filter(files, TRAIN_POOL[key]) if f not in exclude)
    picked = sorted(random.Random(f"{cfg['seed']}:{key}:extend-v1").sample(pool, min(n, len(pool))))
    print(f"[{key}] pool {len(pool)} files (after exclusions) -> extra: {picked}", flush=True)
    return picked


def measure_file(cfg, key, fname, path):
    src = cfg["sources"][key]
    tcol, acol = src["text_column"], src.get("audio_column", "audio")
    out, i = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            audio = row[acol]
            ab = audio.get("bytes") if isinstance(audio, dict) else None
            text = row.get(tcol) or ""
            ex = {"id": f"{key}:{fname}:{i}", "source": key, "language": src["language"],
                  "source_split": "train", "parquet": fname, "row": i,
                  "group": group_of(key, row, fname), "text": text, "text_key": dedup_key(text),
                  "added_by": "kaggle_extend_v1"}
            try:
                ex.update(measure(ab))
                ex["audio_sha1"] = hashlib.sha1(ab).hexdigest()
            except Exception as e:  # undecodable audio
                ex["decode_error"] = f"{type(e).__name__}: {e}"[:200]
            if key == "en_peoples_speech":
                ex["recording"] = ex["group"]
                ex["group"] = MS.en_series(ex["group"])
            out.append(ex)
            i += 1
    return out


def filter_new(rows, held_groups, held_audio, held_text, seen_audio, rejects):
    """Training rules of phase2_make_splits applied to NEW clips. Updates seen_audio and rejects."""
    kept = []
    for ex in rows:
        r = MS.reject_reason(ex, False)
        if not r:
            wps = len(ex["text_key"].split()) / max(ex["duration"], 1e-6)
            if not MS.WPS_MIN <= wps <= MS.WPS_MAX:
                r = "speaking_rate"
            elif ex["group"] in held_groups:
                r = "leak_group_in_val_or_test"
            elif ex["audio_sha1"] in held_audio:
                r = "leak_audio_in_val_or_test"
            elif ex["text_key"] in held_text:
                r = "leak_text_in_val_or_test"
            elif ex["audio_sha1"] in seen_audio:
                r = "duplicate_audio_in_train"
        if r:
            rejects[f"{ex['source']}|{r}"] += 1
            continue
        seen_audio.add(ex["audio_sha1"])
        kept.append(ex)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="data/splits_kaggle")
    ap.add_argument("--extra", nargs="*", default=[], help="source=number_of_extra_train_files")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    token = os.environ.get("HF_TOKEN")
    splits, out = ROOT / args.splits, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    test = check_test_frozen(splits)
    train, val = read_jsonl(splits / "train.jsonl"), read_jsonl(splits / "val.jsonl")
    rebuild_and_verify_frozen(cfg, train + val, token)

    # files that must never become extra training data
    exclude = {e["parquet"] for e in train + val + test}
    for src in cfg["sources"].values():
        for sp in ("test", "validation"):
            exclude |= set((src.get(sp) or {}).get("files", []))
    for files in cfg.get("pilot", {}).get("subsets", {}).values():
        exclude |= set(files)

    held = val + test
    held_groups = {e["group"] for e in held if e.get("group")}
    held_audio = {e["audio_sha1"] for e in held}
    held_text = {e["text_key"] for e in held if len(e["text_key"]) >= MS.TEXT_LEAK_MIN_CHARS}
    seen_audio = {e["audio_sha1"] for e in train}

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    rejects, extra_files, new_rows = Counter(), {}, []
    for spec in args.extra:
        key, n = spec.split("=")
        extra_files[key] = []
        for fname in pick_extra(cfg, api, key, int(n), exclude):
            path = fetch_file(cfg, key, fname, token)
            extra_files[key].append({"file": fname, "bytes": path.stat().st_size, "sha256": sha256(path)})
            kept = filter_new(measure_file(cfg, key, fname, path), held_groups, held_audio, held_text,
                              seen_audio, rejects)
            new_rows += kept
            print(f"[{key}] {fname}: kept {len(kept)} clips", flush=True)

    def hours(rows):
        h = defaultdict(float)
        for e in rows:
            h[e["language"]] += e["duration"] / 3600
        return {k: round(v, 2) for k, v in sorted(h.items())}

    all_train = sorted(train + new_rows, key=lambda e: e["id"])
    write_jsonl(out / "train.jsonl", all_train)
    shutil.copyfile(splits / "val.jsonl", out / "val.jsonl")
    summary = {"frozen_train_hours": hours(train), "new_train_hours": hours(new_rows),
               "total_train_hours": hours(all_train), "train_clips": len(all_train),
               "val_hours": hours(val), "val_unchanged": True, "test_unchanged": True,
               "extra_files": extra_files, "rejects": dict(sorted(rejects.items())),
               "excluded_files": sorted(exclude)}
    (out / "extend_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("frozen_train_hours", "new_train_hours", "total_train_hours",
                                              "train_clips", "rejects")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
