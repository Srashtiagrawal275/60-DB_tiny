"""V5: pack the checked CV 28.0 India-English clips (scripts/v5_cv28_pack.py output) into FLAC parquet and upload to
the private HF dataset. Run with .venv (pyarrow).   python scripts/v5_cv28_upload.py [--dry]
Adds only NEW files (refuses if any exists): v5/en_add/cv28-0000N.parquet, v5/lists/v5_cv28_add.jsonl, v5/en_add/SUMMARY.json
Parquet schema = kaggle/v5_vaani_prep_kernel.py parquet() (= scripts/hf_upload_v2.py); list keys like v5_vaani_add.jsonl.
"""
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "experiments" / "v5" / "cv28_india"
FLAC = Path("D:/STT-60db-data/raw/en_cv28_india_v5/flac16k")
REPO = "srashti0810/60-db-tiny"
SR = 16000
PER_SHARD = 4000
GENDER = {"male_masculine": "Male", "female_feminine": "Female"}


def parquet(rows):
    feats = {"audio": {"sampling_rate": SR, "_type": "Audio"}, **{k: {"dtype": "string", "_type": "Value"} for k in
             ("text", "raw_text", "language", "source", "speaker", "id")}, "duration": {"dtype": "float32", "_type": "Value"}}
    schema = pa.schema([("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("text", pa.string()),
                        ("raw_text", pa.string()), ("language", pa.string()), ("source", pa.string()),
                        ("speaker", pa.string()), ("id", pa.string()), ("duration", pa.float32())],
                       metadata={"huggingface": json.dumps({"info": {"features": feats}})})
    cols = {"audio": [{"bytes": f, "path": None} for _, f in rows], "text": [r["text"] for r, _ in rows],
            "raw_text": [r["raw_text"] for r, _ in rows], "language": [r["language"] for r, _ in rows],
            "source": [r["source"] for r, _ in rows], "speaker": [r["group"] for r, _ in rows],
            "id": [r["id"] for r, _ in rows], "duration": [r["n"] / SR for r, _ in rows]}
    buf = io.BytesIO()
    pq.write_table(pa.table(cols, schema=schema), buf, row_group_size=500, compression="zstd")
    return buf.getvalue()


def main(dry):
    ok = [json.loads(l) for l in open(OUT / "pack_rows.jsonl", encoding="utf-8")]
    ok = sorted((o for o in ok if o["decision"] == "ok"), key=lambda o: o["path"])
    items, shards = [], []
    for k in range(0, len(ok), PER_SHARD):
        rows = []
        for o in ok[k:k + PER_SHARD]:
            b = (FLAC / (o["path"][:-4] + ".flac")).read_bytes()
            x, sr = sf.read(io.BytesIO(b), dtype="int16")
            assert sr == SR and x.ndim == 1 and len(x) == o["n"], o["path"]
            assert hashlib.sha256(x.tobytes()).hexdigest() == o["sha256"], o["path"]   # PCM identical to the checked clip
            r = {"id": f"en_cv28:{o['path']}", "role": "train", "language": "en", "source": "en_cv28_india",
                 "group": f"cv-speaker:{o['client_id']}", "text": o["text"], "raw_text": o["raw_text"], "n": o["n"],
                 "split": "train", "gender": GENDER.get(o["gender"]), "age": o["age"], "sha256": o["sha256"]}
            rows.append((r, b)); items.append(r)
        shards.append((f"v5/en_add/cv28-{len(shards):05d}.parquet", parquet(rows)))
        print(shards[-1][0], len(rows), f"{len(shards[-1][1]) / 1e6:.0f} MB", flush=True)
    lst = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items).encode("utf-8")
    S = {"source": "Common Voice 28.0 English (Mozilla Data Collective cmxnwz1m800fr07o0djeiyo91), CC0; accent exactly "
                   "'India and South Asia (India, Pakistan, Sri Lanka)'; selection scripts/v5_cv28_india.py, checks scripts/v5_cv28_pack.py",
         "clips": len(items), "hours": round(sum(r["n"] for r in items) / SR / 3600, 2),
         "speakers": len({r["group"] for r in items}),
         "hours_by_gender": {str(g): round(sum(r["n"] for r in items if r["gender"] == g) / SR / 3600, 2)
                             for g in Counter(r["gender"] for r in items)},
         "files": {p: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for p, b in shards},
         "list": {"path": "v5/lists/v5_cv28_add.jsonl", "sha256": hashlib.sha256(lst).hexdigest()},
         "pack_summary": json.load(open(OUT / "pack_summary.json", encoding="utf-8"))}
    (OUT / "upload_SUMMARY.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    (OUT / "v5_cv28_add.jsonl").write_bytes(lst)
    print(json.dumps({k: S[k] for k in ("clips", "hours", "speakers", "hours_by_gender")}))
    if dry:
        return
    from huggingface_hub import CommitOperationAdd, HfApi
    from hf_upload_v2 import hf_token
    api = HfApi(token=hf_token())
    existing = set(api.list_repo_files(REPO, repo_type="dataset"))
    new = [p for p, _ in shards] + ["v5/lists/v5_cv28_add.jsonl", "v5/en_add/SUMMARY.json"]
    assert not existing & set(new), f"already on HF: {existing & set(new)}"
    ops = [CommitOperationAdd(p, b) for p, b in shards] + [
        CommitOperationAdd("v5/lists/v5_cv28_add.jsonl", lst),
        CommitOperationAdd("v5/en_add/SUMMARY.json", json.dumps(S, indent=1).encode())]
    c = api.create_commit(REPO, repo_type="dataset", operations=ops, commit_message="v5: CV 28.0 India English (10,600 clips)")
    print("committed", c.oid)


if __name__ == "__main__":
    main("--dry" in sys.argv)
