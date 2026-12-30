"""Kaggle kernel (script) for the V4 pilots: both pilot arms at once, one per T4 GPU (owner 2026-12-16).

Inputs
  /kaggle/input/stt60db-code/code.zip   project code bundle (kaggle/push_v4.py builds and uploads it)
  Kaggle Secret HF_TOKEN                token that can read (and, for checkpoint backup, write) the private HF repo
Steps
  1. unzip the code to /kaggle/working/code; check torch / torchaudio.rnnt_loss (install a pinned pair if missing)
  2. download v4/eval + v4/pilot shards from the HF repo, decode FLAC -> int16 PCM stores in /kaggle/tmp/data/packed,
     rebuild the index lists (v4_pilot_2k, v1_val, v3_eval_vaani, v3_eval_nisp) with offsets into those stores;
     every clip is checked (count, length) against the list
  3. run configs/v4_pilot_noaug.yaml on GPU 0 and configs/v4_pilot_aug.yaml on GPU 1 (train_arch.py resumes from
     runs/<arm>/last.ckpt if present); every 20 min and at the end the run folders (logs, hyps, checkpoints) are
     copied to the HF repo under runs/v4_pilot/<arm>/ as a backup; /kaggle/working is also saved by Kaggle.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

REPO = "srashti0810/60-db-tiny"
CODE = Path("/kaggle/working/code")
DATA = Path("/tmp/stt_data")
PACKED = DATA / "packed"
ARMS = {"v4_pilot_noaug": "0", "v4_pilot_aug": "1"}
LISTS = ["v4_pilot_2k", "v1_val", "v3_eval_vaani", "v3_eval_nisp"]
SR = 16000
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


def token():
    # Private dataset <user>/stt60db-hfkey (hf_token.txt) first: Kaggle Secrets are not available to runs started
    # through the API. Fall back to the HF_TOKEN secret for runs started from the website.
    f = next(iter(Path("/kaggle/input").rglob("hf_token.txt")), None)
    if f is not None:
        log("HF token from private dataset")
        return f.read_text(encoding="utf-8").strip()
    from kaggle_secrets import UserSecretsClient
    log("HF token from Kaggle secret")
    return UserSecretsClient().get_secret("HF_TOKEN")


def setup_code():
    # Kaggle may keep code.zip as is, or unzip it when the dataset is created: accept both.
    zips = list(Path("/kaggle/input").rglob("code.zip"))
    trees = [p.parents[2] for p in Path("/kaggle/input").rglob("src/training/train_arch.py")]
    if CODE.exists():
        shutil.rmtree(CODE)
    if zips:
        CODE.mkdir(parents=True)
        zipfile.ZipFile(zips[0]).extractall(CODE)
    elif trees:
        shutil.copytree(trees[0], CODE)
    else:
        raise SystemExit("code not found under /kaggle/input (is the stt60db-code dataset attached?)")
    log("code from", zips[0] if zips else trees[0])
    (CODE / "configs" / "data.yaml").write_text(f'data_root: "{DATA.as_posix()}"\n', encoding="utf-8")
    import torch
    import torchaudio
    ok = hasattr(torchaudio.functional, "rnnt_loss")
    log("torch", torch.__version__, "torchaudio", torchaudio.__version__, "rnnt_loss", ok,
        "gpus", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    if not ok:
        sh(f"{sys.executable} -m pip install -q torch==2.7.1 torchaudio==2.7.1 --index-url "
           "https://download.pytorch.org/whl/cu126")
    sh(f"{sys.executable} -m pip install -q soundfile pyyaml huggingface_hub")
    st = shutil.disk_usage("/tmp")
    log(f"disk free {st.free / 1e9:.1f} GB")


def prepare_data(tok):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    if (PACKED / "READY").exists():
        log("data already prepared"); return
    PACKED.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=tok)
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith("v4/"))
    where = {}
    for tag, prefix in (("store_eval", "v4/eval/"), ("store_pilot", "v4/pilot/")):
        shards = [f for f in files if f.startswith(prefix) and f.endswith(".parquet")]
        off = 0
        with open(PACKED / f"{tag}.pcm", "wb") as out:
            for f in shards:
                p = hf_hub_download(REPO, f, repo_type="dataset", token=tok, cache_dir=str(DATA / "hf"))
                t = pq.read_table(p, columns=["id", "audio"])
                for i, a in zip(t["id"].to_pylist(), t["audio"].to_pylist()):
                    x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="int16")
                    assert sr == SR and x.ndim == 1, (i, sr, x.shape)
                    out.write(x.tobytes())
                    where[i] = (tag, off, len(x))
                    off += len(x)
                os.remove(os.path.realpath(p))
                log(f"{f}: {t.num_rows} clips, store {tag} {off / SR / 3600:.1f} h")
    for name in LISTS:
        p = hf_hub_download(REPO, f"v4/lists/{name}.jsonl", repo_type="dataset", token=tok, cache_dir=str(DATA / "hf"))
        n_bad = 0
        with open(PACKED / f"{name}.jsonl", "w", encoding="utf-8") as out:
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                tag, off, n = where[r["id"]]
                n_bad += n != r["n"]
                out.write(json.dumps({**r, "pcm_set": tag, "offset": off, "n": n}, ensure_ascii=False) + "\n")
        assert n_bad == 0, (name, n_bad)
        log(f"list {name} ready")
    (PACKED / "READY").write_text("ok")


def backup_loop(tok, stop):
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    while True:
        done = stop.wait(20 * 60)
        for arm in ARMS:
            d = CODE / "runs" / arm
            if d.exists():
                try:
                    api.upload_folder(folder_path=str(d), path_in_repo=f"runs/v4_pilot/{arm}", repo_id=REPO,
                                      repo_type="dataset", commit_message=f"backup {arm}",
                                      ignore_patterns=["ckpt_u*.ckpt"] if not done else None)
                    log("backup ok", arm)
                except Exception as e:  # noqa: BLE001  (read-only token or network: the Kaggle output still has it)
                    log("backup failed", arm, type(e).__name__, str(e)[:200])
        if done:
            return


def main():
    setup_code()
    tok = token()
    prepare_data(tok)
    os.chdir(CODE)
    stop = threading.Event()
    bk = threading.Thread(target=backup_loop, args=(tok, stop), daemon=True)
    bk.start()
    procs = {}
    for arm, gpu in ARMS.items():
        (CODE / "runs" / arm).mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
        f = open(CODE / "runs" / arm / "train.stdout.log", "a", encoding="utf-8")
        procs[arm] = subprocess.Popen([sys.executable, "-u", "src/training/train_arch.py", f"configs/{arm}.yaml"],
                                      cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT)
        log("started", arm, "on GPU", gpu)
    while any(p.poll() is None for p in procs.values()):
        time.sleep(300)
        for arm in ARMS:
            lines = (CODE / "runs" / arm / "train.stdout.log").read_text(encoding="utf-8").splitlines()
            last = [l for l in lines if l.startswith("{")][-1:] or lines[-1:]
            log(arm, (last[0] if last else "")[:160])
    for arm, p in procs.items():
        log(arm, "exit code", p.returncode)
    stop.set()
    bk.join()
    log("done")


if __name__ == "__main__" or "get_ipython" in globals():
    main()
