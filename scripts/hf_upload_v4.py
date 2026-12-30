"""Upload the V4 prepared data (scripts/v4_build.py) to the PRIVATE Hugging Face dataset repo, for Kaggle training
(owner 2026-12-16: "push the prepared data into hugging face").

Reuses scripts/hf_upload_v2.py (same FLAC-in-Parquet format, shards built in memory - no temp files, resumable, refuses
a non-private repo, write-role HF_TOKEN from .env never printed). Audio is the exact packed int16 (FLAC is lossless).

Repo layout (all under v4/):
  v4/eval/<set>-NNNNN-of-NNNNN.parquet      v3_eval_vaani, v3_eval_nisp, v1_val  (uploaded first)
  v4/pilot/pilot-NNNNN-of-NNNNN.parquet     unique clips of v4_pilot_2k (118 h)
  v4/rest/rest-NNNNN-of-NNNNN.parquet       v4_full clips not in the pilot (220 h)
  v4/lists/<name>.jsonl                     v4_full, v4_full_w, v4_pilot_2k and the eval lists: one row per list entry
                                            (id, language, source, group, text, n) - duplicates kept (Vaani weight)
Usage:
  python scripts/hf_upload_v4.py --plan                 sizes only, no network
  python scripts/hf_upload_v4.py --upload [--limit-shards N]
  python scripts/hf_upload_v4.py --verify
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_upload_v2 as H  # noqa: E402

PROJECT = H.PROJECT
PACKED = H.PACKED
REPO = H.REPO
SR = H.SR
LOG = PROJECT / "experiments" / "v4" / "hf_upload_log.jsonl"
EVALS = ["v3_eval_vaani", "v3_eval_nisp", "v1_val"]
LISTS = ["v4_full", "v4_full_w", "v4_pilot_2k"] + EVALS
LIST_KEYS = ("id", "language", "source", "group", "text", "n")


def rows_of(name):
    return [json.loads(l) for l in open(PACKED / f"{name}.jsonl", encoding="utf-8")]


def uniq(rows):
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"]); out.append(r)
    return out


def plan():
    out = []
    for e in EVALS:
        sh = H.shards(rows_of(e))
        out += [(e, f"v4/eval/{e}-{i:05d}-of-{len(sh):05d}.parquet", s) for i, s in enumerate(sh)]
    pilot = uniq(rows_of("v4_pilot_2k"))
    pid = {r["id"] for r in pilot}
    rest = [r for r in rows_of("v4_full") if r["id"] not in pid]
    for tag, rows in (("pilot", pilot), ("rest", rest)):
        sh = H.shards(rows)
        out += [(tag, f"v4/{tag}/{tag}-{i:05d}-of-{len(sh):05d}.parquet", s) for i, s in enumerate(sh)]
    return out


def list_blob(name):
    b = io.StringIO()
    for r in rows_of(name):
        b.write(json.dumps({k: r[k] for k in LIST_KEYS}, ensure_ascii=False) + "\n")
    return b.getvalue().encode("utf-8")


def show_plan():
    p = plan()
    agg = {}
    for tag, path, rows in p:
        a = agg.setdefault(tag, [0, 0, 0.0])
        a[0] += 1; a[1] += len(rows); a[2] += sum(r["n"] for r in rows) / SR / 3600
    for k, (s, c, h) in agg.items():
        print(f"{k:14s} shards {s:3d} clips {c:7d} hours {h:7.2f}  ~{h * 0.115 * 0.6:5.1f} GB FLAC (est.)")


def upload(limit):
    from huggingface_hub import HfApi
    api = HfApi(token=H.hf_token())
    assert api.dataset_info(REPO).private, "refusing to upload: repo is not private"
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for name in LISTS:  # small; always refreshed so lists match the shards
        api.upload_file(path_or_fileobj=list_blob(name), path_in_repo=f"v4/lists/{name}.jsonl", repo_id=REPO,
                        repo_type="dataset", commit_message=f"v4 list {name}")
    print("lists uploaded", flush=True)
    pcms, done = {}, 0
    for tag, path, rows in plan():
        if path in have:
            continue
        if limit is not None and done >= limit:
            break
        t0 = time.time()
        blob = H.build(rows, pcms.setdefault(tag, H.PCM(tag if tag in EVALS else "v1_train")))
        t1 = time.time()
        for attempt in range(6):
            try:
                api.upload_file(path_or_fileobj=blob, path_in_repo=path, repo_id=REPO, repo_type="dataset",
                                commit_message=f"Add {path} ({len(rows)} clips)")
                break
            except Exception as e:
                if attempt == 5:
                    raise
                print(f"retry {attempt + 1} for {path}: {type(e).__name__}", flush=True)
                time.sleep(30 * (attempt + 1))
        rec = {"time": time.strftime("%H:%M:%S"), "path": path, "clips": len(rows),
               "hours": round(sum(r["n"] for r in rows) / SR / 3600, 3), "mb": round(len(blob) / 1e6, 1),
               "build_s": round(t1 - t0), "upload_s": round(time.time() - t1),
               "mbit_s": round(len(blob) * 8 / 1e6 / max(time.time() - t1, 1), 1)}
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        done += 1
        del blob


def verify():
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq
    tok = H.hf_token()
    api, fs = HfApi(token=tok), HfFileSystem(token=tok)
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    ok = all(f"v4/lists/{n}.jsonl" in have for n in LISTS)
    for tag, path, rows in plan():
        if path not in have:
            print("MISSING", path); ok = False; continue
        with fs.open(f"datasets/{REPO}/{path}", "rb") as f:
            t = pq.read_table(f, columns=["id"])
        good = t["id"].to_pylist() == [r["id"] for r in rows]
        ok &= good
        print("OK " if good else "BAD", path, t.num_rows, flush=True)
    print("VERIFY", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit-shards", type=int, default=None)
    a = ap.parse_args()
    if a.plan:
        show_plan()
    if a.upload:
        upload(a.limit_shards)
    if a.verify:
        verify()
