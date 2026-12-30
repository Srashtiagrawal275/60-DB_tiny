"""Upload the V2 training pool + validation set to a PRIVATE Hugging Face dataset repo (2026-12-11).

Run with the system Python (has huggingface_hub, pyarrow, soundfile):
    python scripts/hf_upload_v2.py --check            # local round-trip test on 200 clips, no network writes
    python scripts/hf_upload_v2.py --upload --limit-shards 1   # upload only the first train shard (then verify it)
    python scripts/hf_upload_v2.py --upload           # everything (resumable: shards already in the repo are skipped)
    python scripts/hf_upload_v2.py --verify           # compare repo contents with the local lists

* Reads only. Local audio / manifests are never modified; nothing is written to disk except a small local log.
* Each shard (~6 h of audio) is built IN MEMORY (FLAC-in-Parquet) and uploaded from memory, so no temp files.
* Shard assignment is deterministic (manifest order, fixed audio-seconds budget) so a re-run resumes cleanly.
* HF_TOKEN is read from .env and is never printed.
"""
import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[1]
PACKED = Path("D:/STT-60db-data/packed")
REPO = "srashti0810/60-db-tiny"
SR = 16000
SHARD_SECONDS = 6 * 3600
SPLITS = {"train": "v2_pool", "validation": "v1_val"}
LOG = PROJECT / "experiments" / "v2" / "hf_upload_log.jsonl"

FEATURES = {
    "audio": {"sampling_rate": SR, "_type": "Audio"},
    "text": {"dtype": "string", "_type": "Value"},
    "raw_text": {"dtype": "string", "_type": "Value"},
    "language": {"dtype": "string", "_type": "Value"},
    "source": {"dtype": "string", "_type": "Value"},
    "speaker": {"dtype": "string", "_type": "Value"},
    "id": {"dtype": "string", "_type": "Value"},
    "duration": {"dtype": "float32", "_type": "Value"},
}
SCHEMA = pa.schema(
    [("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
     ("text", pa.string()), ("raw_text", pa.string()), ("language", pa.string()), ("source", pa.string()),
     ("speaker", pa.string()), ("id", pa.string()), ("duration", pa.float32())],
    metadata={"huggingface": json.dumps({"info": {"features": FEATURES}})})


def hf_token():
    """.env may hold several HF_TOKEN lines (older read-only ones too): use the first one that has a write role."""
    import urllib.request
    toks = [m.group(1).strip().strip('"').strip("'") for line in open(PROJECT / ".env", encoding="utf-8")
            if (m := re.match(r"\s*HF_TOKEN\s*=\s*(.*)", line))]
    for t in toks:
        try:
            req = urllib.request.Request("https://huggingface.co/api/whoami-v2", headers={"Authorization": "Bearer " + t})
            with urllib.request.urlopen(req) as r:
                if json.loads(r.read().decode())["auth"]["accessToken"].get("role") == "write":
                    return t
        except Exception:
            continue
    sys.exit(f"no HF_TOKEN with write role in .env ({len(toks)} found)")


def load_rows(list_name):
    rows = [json.loads(l) for l in open(PACKED / f"{list_name}.jsonl", encoding="utf-8")]
    meta = json.load(open(PACKED / f"{list_name}.meta.json", encoding="utf-8"))
    assert len(rows) == meta["clips"], (list_name, len(rows), meta["clips"])
    return rows


class PCM:
    def __init__(self, own):
        self.own, self.maps = own, {}

    def get(self, r):
        name = r.get("pcm_set", self.own)
        if name not in self.maps:
            p = Path(name + ".pcm") if Path(name).is_absolute() else PACKED / f"{name}.pcm"
            self.maps[name] = np.memmap(p, dtype="<i2", mode="r")
        a = np.asarray(self.maps[name][r["offset"]: r["offset"] + r["n"]])
        assert a.shape[0] == r["n"], r["id"]
        return a


def shards(rows):
    out, cur, sec = [], [], 0.0
    for r in rows:
        cur.append(r)
        sec += r["n"] / SR
        if sec >= SHARD_SECONDS:
            out.append(cur)
            cur, sec = [], 0.0
    if cur:
        out.append(cur)
    return out


def flac(a):
    b = io.BytesIO()
    sf.write(b, a, SR, format="FLAC", subtype="PCM_16")
    return b.getvalue()


def build(rows, pcm):
    cols = {k: [] for k in SCHEMA.names}
    for r in rows:
        cols["audio"].append({"bytes": flac(pcm.get(r)), "path": None})
        cols["text"].append(r["text"])
        cols["raw_text"].append(r.get("raw_text", r["text"]))
        cols["language"].append(r["language"])
        cols["source"].append(r["source"])
        cols["speaker"].append(r.get("group", ""))
        cols["id"].append(r["id"])
        cols["duration"].append(r["n"] / SR)
    buf = io.BytesIO()
    pq.write_table(pa.table(cols, schema=SCHEMA), buf, row_group_size=500, compression="zstd")
    return buf.getvalue()


def plan():
    out = []
    for split, name in SPLITS.items():
        rows = load_rows(name)
        sh = shards(rows)
        for i, s in enumerate(sh):
            out.append((split, name, f"data/{split}-{i:05d}-of-{len(sh):05d}.parquet", s))
    return out


def check():
    """Local round trip on 200 clips from every source: FLAC decode must equal the original int16 exactly."""
    rows = load_rows("v2_pool")
    by_src = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    sample = [r for v in by_src.values() for r in v[:: max(1, len(v) // 22)][:22]]
    pcm = PCM("v2_pool")
    blob = build(sample, pcm)
    t = pq.read_table(io.BytesIO(blob))
    bad = 0
    for i, r in enumerate(sample):
        a, sr = sf.read(io.BytesIO(t["audio"][i]["bytes"].as_py()), dtype="int16")
        bad += int(sr != SR or not np.array_equal(a, pcm.get(r)) or t["text"][i].as_py() != r["text"])
    meta = json.loads(t.schema.metadata[b"huggingface"])
    raw = sum(r["n"] for r in sample) * 2
    print(json.dumps({"clips": len(sample), "sources": len(by_src), "mismatches": bad, "raw_mb": round(raw / 1e6, 1),
                      "parquet_mb": round(len(blob) / 1e6, 1), "ratio": round(len(blob) / raw, 3),
                      "features": list(meta["info"]["features"])}))
    return bad == 0


def upload(limit):
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token())
    info = api.dataset_info(REPO)
    assert info.private, "refusing to upload: repo is not private"
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    pcms, done = {}, 0
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for split, name, path, rows in plan():
        if path in have:
            continue
        if limit is not None and done >= limit:
            break
        t0 = time.time()
        blob = build(rows, pcms.setdefault(name, PCM(name)))
        t1 = time.time()
        for attempt in range(5):
            try:
                api.upload_file(path_or_fileobj=blob, path_in_repo=path, repo_id=REPO, repo_type="dataset",
                                commit_message=f"Add {path} ({len(rows)} clips)")
                break
            except Exception as e:  # network hiccup: retry with backoff
                if attempt == 4:
                    raise
                print(f"retry {attempt + 1} for {path}: {type(e).__name__}", flush=True)
                time.sleep(30 * (attempt + 1))
        rec = {"path": path, "clips": len(rows), "hours": round(sum(r["n"] for r in rows) / SR / 3600, 3),
               "mb": round(len(blob) / 1e6, 1), "build_s": round(t1 - t0), "upload_s": round(time.time() - t1)}
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        done += 1


def verify():
    from huggingface_hub import HfApi, HfFileSystem
    tok = hf_token()
    api, fs = HfApi(token=tok), HfFileSystem(token=tok)
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    ok = True
    for split, name, path, rows in plan():
        if path not in have:
            print("MISSING", path)
            ok = False
            continue
        with fs.open(f"datasets/{REPO}/{path}", "rb") as f:
            t = pq.read_table(f, columns=["id", "duration"])
        good = t["id"].to_pylist() == [r["id"] for r in rows]
        ok &= good
        print(("OK " if good else "BAD"), path, t.num_rows, round(sum(t["duration"].to_pylist()) / 3600, 3), "h", flush=True)
    print("VERIFY", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit-shards", type=int, default=None)
    a = ap.parse_args()
    if a.check:
        print("CHECK", "PASS" if check() else "FAIL")
    if a.upload:
        upload(a.limit_shards)
    if a.verify:
        verify()
