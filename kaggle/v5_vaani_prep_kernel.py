# V5 step 2 (owner 2026-12-18): fetch the UNUSED Vaani clips chosen by scripts/v5_vaani_select.py, run the same audio
# checks as the clips already in training, and upload them to the PRIVATE HF repo in the training format
# (FLAC-in-Parquet, same schema as scripts/hf_upload_v2.py). CPU only - uses no GPU quota.
#
#   source : HF ARTPARK-IISc/Vaani-transcription-part (gated, CC BY 4.0; terms accepted by the owner's HF account)
#   input  : srashti0810/60-db-tiny  v5/meta/vaani_select.jsonl  (role train / dev, parquet file + row group + row)
#   output : v5/vaani_add/train-NNNNN.parquet  + v5/vaani_add/dev-NNNNN.parquet (only if the shard has dev clips)
#            v5/vaani_add/lists/train-NNNNN.jsonl (one row per accepted clip, train AND dev, role field; written LAST
#            in the same commit = "shard done" marker -> a restarted session skips finished shards)
#            v5/vaani_add/rejects/train-NNNNN.json, and at the end v5/lists/v5_vaani_add.jsonl, v5_dev_vaani.jsonl,
#            v5/vaani_add/SUMMARY.json
#   audio checks (identical rules to scripts/vaani_audit.py fetch + scripts/v2_pack.qc): 16 kHz mono PCM_16, header
#   duration = filename duration (+-0.15 s), no duplicate audio, SNR >= 15 dB, speech activity >= 25 %, duration 1-20 s,
#   clipping <= 0.1 %, speaking rate 6-25 chars/s of active audio, CTC-feasible, no unknown token.
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
REPO = "srashti0810/60-db-tiny"
SRC = "datasets/ARTPARK-IISc/Vaani-transcription-part/audio"
SR = 16000
RG_PER_SHARD = 200
CODE = Path("/tmp/code")
TIME_LIMIT_MIN = 690          # stop starting new shards after this (Kaggle CPU session limit 12 h)


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def token():
    f = next(iter(Path("/kaggle/input").rglob("hf_token.txt")), None)
    if f is not None:
        return f.read_text(encoding="utf-8").strip()
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret("HF_TOKEN")


def setup():
    subprocess.run(f"{sys.executable} -m pip install -q soundfile huggingface_hub pyarrow", shell=True, check=True)
    # Kaggle sometimes unpacks code.zip itself (same handling as kaggle/v4_full_kernel.py setup_code)
    zips = list(Path("/kaggle/input").rglob("code.zip"))
    trees = [p.parents[2] for p in Path("/kaggle/input").rglob("src/text/tokenizer.py")]
    shutil.rmtree(CODE, ignore_errors=True)
    if zips:
        CODE.mkdir(parents=True)
        zipfile.ZipFile(zips[0]).extractall(CODE)
    elif trees:
        shutil.copytree(trees[0], CODE)
    else:
        raise SystemExit("code not found under /kaggle/input")
    assert (CODE / "tokenizers" / "cp_test4_v1.json").exists(), "tokenizer missing from code bundle"
    log("code from", zips[0] if zips else trees[0])
    sys.path.insert(0, str(CODE))


# ------------------------------------------------------------------ audio checks (copied from the local scripts)
FRAME, HOP = 400, 160
_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        sys.path.insert(0, str(CODE))
        from src.text.tokenizer import Tokenizer
        _TOK = Tokenizer.load(CODE / "tokenizers" / "cp_test4_v1.json")
    return _TOK


def score(x):  # scripts/iv_quality_score.py score()
    import numpy as np
    x = x.astype(np.float32) / 32768.0
    n = 1 + max(0, (len(x) - FRAME) // HOP)
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[np.minimum(idx, len(x) - 1)]
    fr = fr - fr.mean(axis=1, keepdims=True)
    e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    live = e > -85.0
    if live.sum() < 10:
        return 0.0, 0.0
    el = e[live]
    floor, top = np.percentile(el, 10), np.percentile(el, 95)
    return float(top - floor), float((e > floor + 10).mean())


def ctc_frames(n):
    f = 0 if n < 400 else (n - 400) // 160 + 1
    for _ in range(2):
        f = 0 if f <= 0 else (f - 1) // 2 + 1
    return f


LAT = re.compile(r"[^a-z' ]")
DEV = re.compile(r"[^ऀ-ॿa-z' ]")


def qc(pcm, text, script):  # scripts/v2_pack.py qc()
    import numpy as np
    n = len(pcm); d = n / SR
    if not 1.0 <= d <= 20.0: return "duration"
    if not text.strip(): return "empty_text"
    if any(c.isdigit() for c in text) or (LAT if script == "latin" else DEV).search(text): return "text_chars"
    ids = _tok().encode(text)
    if 1 in ids: return "unknown_token"
    x = pcm.astype(np.float32) / 32768
    if (np.abs(x) > 0.999).mean() > 0.001: return "clipping"
    fr = 320; m = n // fr
    e = 10 * np.log10(np.maximum((x[:m * fr].reshape(m, fr) ** 2).mean(1), 1e-12))
    act_s = (e > e.max() - 35).sum() * fr / SR
    cps = len(text.replace(" ", "")) / max(act_s, 0.1)
    if not 6.0 <= cps <= 25.0: return "speaking_rate"
    need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
    if ctc_frames(n) < need: return "ctc_infeasible"
    return None


def check_clip(args):
    """worker: (selection row, wav bytes) -> (row, flac bytes or None, reject reason or None, sha256)"""
    import numpy as np
    import soundfile as sf
    r, b = args
    h = hashlib.sha256(b).hexdigest()
    x, sr = sf.read(io.BytesIO(b), dtype="int16", always_2d=True)
    info = sf.info(io.BytesIO(b))
    if sr != SR or x.shape[1] != 1 or info.subtype != "PCM_16":
        return r, None, "format", h
    pcm = x[:, 0]
    if abs(len(pcm) / SR - r["dur"]) > 0.15:
        return r, None, "duration_mismatch_header_vs_filename", h
    snr, act = score(pcm)
    if snr < 15.0:
        return r, None, "snr_below_15db", h
    if act < 0.25:
        return r, None, "speech_activity_below_25pct", h
    why = qc(pcm, r["text"], "latin" if r["language"] == "en" else "devanagari")
    if why:
        return r, None, why, h
    buf = io.BytesIO()
    sf.write(buf, pcm, SR, format="FLAC", subtype="PCM_16")
    return {**r, "n": int(len(pcm))}, buf.getvalue(), None, h


# ------------------------------------------------------------------ parquet (schema = scripts/hf_upload_v2.py)
def parquet(rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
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


LIST_KEYS = ("id", "role", "language", "source", "group", "text", "raw_text", "n", "split", "gender", "state",
             "district", "sha256")


def main():
    setup()
    from huggingface_hub import CommitOperationAdd, HfApi, HfFileSystem, hf_hub_download
    import pyarrow.parquet as pq
    tok = token()
    api, fs = HfApi(token=tok), HfFileSystem(token=tok)
    sel_p = hf_hub_download(REPO, "v5/meta/vaani_select.jsonl", repo_type="dataset", token=tok, cache_dir="/tmp/hf")
    sel = [json.loads(l) for l in open(sel_p, encoding="utf-8")]
    log(f"selection: {len(sel)} clips, {sum(r['dur'] for r in sel) / 3600:.1f} h")
    by_rg = defaultdict(dict)
    for r in sel:
        by_rg[(r["folder"], r["file"], r["row_group"])][r["row"]] = r
    rgs = sorted(by_rg)
    shards = [rgs[i:i + RG_PER_SHARD] for i in range(0, len(rgs), RG_PER_SHARD)]
    log(f"{len(rgs)} row groups -> {len(shards)} shards")
    existing = set(api.list_repo_files(REPO, repo_type="dataset"))
    seen_hash = {}
    for f in sorted(existing):
        if f.startswith("v5/vaani_add/lists/") and f.endswith(".jsonl"):
            for l in open(hf_hub_download(REPO, f, repo_type="dataset", token=tok, cache_dir="/tmp/hf"), encoding="utf-8"):
                x = json.loads(l); seen_hash[x["sha256"]] = x["id"]

    def load(key):
        folder, file, g = key
        for attempt in range(5):
            try:
                pf = pq.ParquetFile(fs.open(f"{SRC}/{folder}/{file}", block_size=4 * 1024 * 1024))
                start = sum(pf.metadata.row_group(i).num_rows for i in range(g))
                tab = pf.read_row_group(g, columns=["audio"]).to_pylist()
                return key, start, tab
            except Exception as e:  # noqa: BLE001
                log(f"retry {attempt + 1} {key}: {type(e).__name__}")
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(f"could not read {key}")

    total = Counter()
    with ProcessPoolExecutor(4) as pool:
        for si, block in enumerate(shards):
            name = f"train-{si:05d}"
            if f"v5/vaani_add/lists/{name}.jsonl" in existing:
                log(f"{name} already done, skipped"); continue
            if (time.time() - T0) / 60 > TIME_LIMIT_MIN:
                log("time limit reached; run the notebook again to continue (finished shards are kept)"); return
            acc, rej, n_jobs = {"train": [], "dev": []}, Counter(), 0
            for b0 in range(0, len(block), 24):  # small batches: a row group holds the audio of ALL its rows
                jobs = []
                with ThreadPoolExecutor(12) as ex:
                    for key, start, tab in ex.map(load, block[b0:b0 + 24]):
                        for row, r in by_rg[key].items():
                            a = tab[row - start]["audio"]
                            assert a["path"] == r["audio_path"], (a["path"], r["audio_path"])
                            jobs.append((r, a["bytes"]))
                        del tab
                n_jobs += len(jobs)
                for r, flac, why, h in pool.map(check_clip, jobs, chunksize=32):
                    if why is None and h in seen_hash:
                        why = "duplicate_audio"
                    seen_hash.setdefault(h, r["id"])
                    if why:
                        rej[f"{r['language']}|{why}"] += 1
                        continue
                    r["sha256"] = h
                    acc[r["role"]].append((r, flac))
            jobs = range(n_jobs)
            ops = []
            for role, rows in acc.items():
                if rows:
                    ops.append(CommitOperationAdd(f"v5/vaani_add/{role if role == 'dev' else 'train'}-{si:05d}.parquet",
                                                  parquet(rows)))
            lst = "".join(json.dumps({k: r.get(k) for k in LIST_KEYS}, ensure_ascii=False) + "\n"
                          for role in ("train", "dev") for r, _ in acc[role])
            ops.append(CommitOperationAdd(f"v5/vaani_add/rejects/{name}.json", json.dumps(rej, indent=1).encode()))
            ops.append(CommitOperationAdd(f"v5/vaani_add/lists/{name}.jsonl", lst.encode("utf-8")))  # marker last
            for attempt in range(5):
                try:
                    api.create_commit(REPO, repo_type="dataset", operations=ops, commit_message=f"v5 vaani {name}")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"commit retry {attempt + 1}: {type(e).__name__} {e}"[:300]); time.sleep(30 * (attempt + 1))
            else:
                raise RuntimeError(f"upload failed for {name}")
            h_acc = {role: sum(r["n"] for r, _ in rows) / SR / 3600 for role, rows in acc.items()}
            total.update({f"accepted_{k}_h": v for k, v in h_acc.items()})
            log(f"{name}: {len(jobs)} clips, accepted train {h_acc['train']:.2f} h / dev {h_acc['dev']:.2f} h, "
                f"rejected {sum(rej.values())} {dict(rej.most_common(4))}")
    # final lists (all shards done)
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("v5/vaani_add/lists/") and f.endswith(".jsonl"))
    if len(files) != len(shards):
        log(f"only {len(files)}/{len(shards)} shards done; run again"); return
    rows = []
    for f in files:
        rows += [json.loads(l) for l in open(hf_hub_download(REPO, f, repo_type="dataset", token=tok,
                                                             cache_dir="/tmp/hf"), encoding="utf-8")]
    out, summ = {"train": [], "dev": []}, defaultdict(Counter)  # lists + join (+= on a str was quadratic, 2026-12-18)
    for r in rows:
        out[r["role"]].append(json.dumps(r, ensure_ascii=False) + "\n")
        summ[f"{r['role']}|{r['language']}"]["clips"] += 1
        summ[f"{r['role']}|{r['language']}"]["hours"] += r["n"] / SR / 3600
    rej = Counter()
    for f in files:
        rej.update(json.load(open(hf_hub_download(REPO, f.replace("/lists/", "/rejects/").replace(".jsonl", ".json"),
                                                  repo_type="dataset", token=tok, cache_dir="/tmp/hf"))))
    S = {"selection_clips": len(sel), "selection_hours": round(sum(r["dur"] for r in sel) / 3600, 2),
         "accepted": {k: {"clips": v["clips"], "hours": round(v["hours"], 2)} for k, v in sorted(summ.items())},
         "rejected": dict(rej.most_common()), "duplicates_in_accepted": len(rows) - len({r["sha256"] for r in rows})}
    api.create_commit(REPO, repo_type="dataset", commit_message="v5 vaani lists", operations=[
        CommitOperationAdd("v5/lists/v5_vaani_add.jsonl", "".join(out["train"]).encode("utf-8")),
        CommitOperationAdd("v5/lists/v5_dev_vaani.jsonl", "".join(out["dev"]).encode("utf-8")),
        CommitOperationAdd("v5/vaani_add/SUMMARY.json", json.dumps(S, indent=1).encode())])
    log("COMPLETE", json.dumps(S))


if not os.environ.get("V5_PREP_IMPORT_ONLY"):
    main()
