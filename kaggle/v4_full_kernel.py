"""Kaggle notebook for the V4 FULL training run (owner 2026-12-16). Safe to run again and again, from either account:
every session continues the same run from the latest checkpoint on Hugging Face.

Inputs: dataset <user>/stt60db-code (code.zip or unzipped code), HF token from dataset <user>/stt60db-hfkey
(hf_token.txt) or Kaggle Secret HF_TOKEN. GPU T4 x2, internet on.
Session:
  1. LOCK   runs/v4_full/LOCK.json on HF: refuse to start if another session wrote a heartbeat in the last 45 min
            (two accounts must never train the same run at once); then take the lock.
  2. CODE   unzip, configs/data.yaml -> /tmp/stt_data.
  3. RESUME download runs/v4_full/{last.ckpt, log.jsonl, meta.json, tokenizer.json, best.ckpt} from HF if present.
  4. DATA   download v4/{eval,pilot,rest} shards, decode FLAC -> int16 PCM (one store per shard, 4 processes),
            rebuild v4_full_w4 + eval lists with offsets; every list entry checked (id found, length equal).
  5. TRAIN  torchrun --nproc_per_node 2 src/training/train_arch.py configs/v4_full.yaml. The config's max_minutes
            makes training stop by itself (evaluation + checkpoint) well before Kaggle's 12 h limit.
  6. BACKUP every 10 min and after every 75-min segment: last/best + every kept ckpt_u*.ckpt + logs + hyps ->
            HF runs/v4_full/ (+ heartbeat); final backup at the end; then the lock is released.
"""
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = "srashti0810/60-db-tiny"
RUN = "v4_full"
CODE = Path("/kaggle/working/code")
DATA = Path("/tmp/stt_data")
PACKED = DATA / "packed"
LISTS = ["v4_full_w4", "v1_val", "v3_eval_vaani", "v3_eval_nisp"]
SR = 16000
T0 = time.time()
# Kaggle hard limit 12 h = 720 min per session, counted from session start (T0), data preparation included.
TRAIN_END_MIN = 680   # training stops itself (save, all checkpoints backed up) at session minute 680 (11 h 20)
STOP_FILE_MIN = 695   # emergency stop file if the trainer is still running at 11 h 35
KILL_MIN = 705        # hard stop at 11 h 45; resume point = last.ckpt (saved every 250 updates)
STOP_FILE = "/tmp/stt_data/STOP"
MAX_UPDATES = 36200   # = configs/v4_full.yaml max_updates (5 epochs)
STALL_MIN = 30        # no new training output for 30 min (an evaluation takes < 10 min) = frozen
SEGMENT_MIN = 40      # planned restart every 40 min (save, no eval). Session 1 (2026-12-17): host RAM grew
                      # ~0.4 GB/min (7 -> 31 GB in ~60 min) and killed every 75-min segment at ~60 min
RAM_STOP_GB = 26.0    # memory guard: above this, stop file -> trainer saves and restarts cleanly (no crash)
MAX_CRASHES = 3       # unplanned restarts (crash / freeze) per session
SESSION = f"{os.environ.get('KAGGLE_USERNAME') or os.environ.get('KAGGLE_KERNEL_RUN_TYPE', 'kaggle')}-" \
          f"{socket.gethostname()}-{int(T0)}"


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


def token():
    f = next(iter(Path("/kaggle/input").rglob("hf_token.txt")), None)
    if f is not None:
        log("HF token from private dataset")
        return f.read_text(encoding="utf-8").strip()
    from kaggle_secrets import UserSecretsClient
    log("HF token from Kaggle secret")
    return UserSecretsClient().get_secret("HF_TOKEN")


# ------------------------------------------------------------------------------------------------------- lock
def read_lock(api):
    from huggingface_hub import hf_hub_download
    try:
        p = hf_hub_download(REPO, f"runs/{RUN}/LOCK.json", repo_type="dataset", token=api.token, force_download=True,
                            cache_dir=str(DATA / "hf"))
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001  (no lock file yet)
        return None


def write_lock(api, state):
    rec = {"session": SESSION, "state": state, "time": time.time(), "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    api.upload_file(path_or_fileobj=json.dumps(rec).encode(), path_in_repo=f"runs/{RUN}/LOCK.json", repo_id=REPO,
                    repo_type="dataset", commit_message=f"lock {state} {SESSION}")


def take_lock(api):
    cur = read_lock(api)
    if cur and cur.get("state") == "running" and time.time() - cur["time"] < 45 * 60:
        raise SystemExit(f"ANOTHER SESSION IS TRAINING ({cur['session']}, heartbeat {cur['utc']} UTC). Not starting.")
    write_lock(api, "running")
    log("lock taken", SESSION)


# ------------------------------------------------------------------------------------------------------- setup
def setup_code():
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
        raise SystemExit("code not found under /kaggle/input")
    (CODE / "configs" / "data.yaml").write_text(f'data_root: "{DATA.as_posix()}"\n', encoding="utf-8")
    import torch
    import torchaudio
    log("torch", torch.__version__, "rnnt_loss", hasattr(torchaudio.functional, "rnnt_loss"), "gpus",
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        f"disk free {shutil.disk_usage('/tmp').free / 1e9:.0f} GB")
    assert hasattr(torchaudio.functional, "rnnt_loss"), "torchaudio without rnnt_loss"
    sh(f"{sys.executable} -m pip install -q soundfile pyyaml huggingface_hub")


def resume(api):
    from huggingface_hub import hf_hub_download
    have = set(api.list_repo_files(REPO, repo_type="dataset"))
    d = CODE / "runs" / RUN
    d.mkdir(parents=True, exist_ok=True)
    got = []
    for f in ("last.ckpt", "best.ckpt", "log.jsonl", "meta.json", "tokenizer.json"):
        if f"runs/{RUN}/{f}" in have:
            p = hf_hub_download(REPO, f"runs/{RUN}/{f}", repo_type="dataset", token=api.token, cache_dir=str(DATA / "hf"))
            shutil.copy(p, d / f)
            got.append(f)
    if "last.ckpt" not in got:  # first session: warm start from Model 2 u4000 (config init_from)
        p = hf_hub_download(REPO, "runs/v4_full_init/m2_u4000.ckpt", repo_type="dataset", token=api.token,
                            cache_dir=str(DATA / "hf"))
        (CODE / "init").mkdir(exist_ok=True)
        shutil.copy(p, CODE / "init" / "m2_u4000.ckpt")
        got.append("init/m2_u4000.ckpt (warm start)")
    log("resume files:", got)


# -------------------------------------------------------------------------------------------------------- data
def _decode(args):
    path, store = args
    import numpy as np  # noqa: F401
    import pyarrow.parquet as pq
    import soundfile as sf
    t = pq.read_table(path, columns=["id", "audio"])
    where, off = {}, 0
    with open(store, "wb") as out:
        for i, a in zip(t["id"].to_pylist(), t["audio"].to_pylist()):
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="int16")
            assert sr == SR and x.ndim == 1, (i, sr, x.shape)
            out.write(x.tobytes())
            where[i] = (Path(store).stem, off, len(x))
            off += len(x)
    os.remove(os.path.realpath(path))
    return where


def prepare_data(api):
    from huggingface_hub import hf_hub_download, snapshot_download
    if (PACKED / "READY").exists():
        log("data already prepared"); return
    PACKED.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(("v4/eval/", "v4/pilot/", "v4/rest/")) and f.endswith(".parquet"))
    log(f"downloading {len(files)} shards")
    root = snapshot_download(REPO, repo_type="dataset", token=api.token, allow_patterns=["v4/eval/*", "v4/pilot/*",
                             "v4/rest/*", "v4/lists/*"], cache_dir=str(DATA / "hf"), max_workers=8)
    log("download done")
    jobs = [(str(Path(root) / f), str(PACKED / ("s_" + Path(f).stem.replace("-", "_") + ".pcm"))) for f in files]
    where = {}
    with ProcessPoolExecutor(4) as ex:
        for n, w in enumerate(ex.map(_decode, jobs), 1):
            where.update(w)
            if n % 10 == 0 or n == len(jobs):
                log(f"decoded {n}/{len(jobs)} shards, {sum(v[2] for v in where.values()) / SR / 3600:.1f} h")
    for name in LISTS:
        n_bad = 0
        with open(PACKED / f"{name}.jsonl", "w", encoding="utf-8") as out:
            for line in open(Path(root) / f"v4/lists/{name}.jsonl", encoding="utf-8"):
                r = json.loads(line)
                store, off, n = where[r["id"]]
                n_bad += n != r["n"]
                out.write(json.dumps({**r, "pcm_set": store, "offset": off, "n": n}, ensure_ascii=False) + "\n")
        assert n_bad == 0, (name, n_bad)
        log(f"list {name} ready")
    (PACKED / "READY").write_text("ok")


# ------------------------------------------------------------------------------------------------------ backup
BACKUP_LOCK = threading.Lock()


def backup(api, final=False):
    """Everything in runs/v4_full (last/best + every kept ckpt_u*.ckpt + logs) -> HF; unchanged files are skipped."""
    d = CODE / "runs" / RUN
    if d.exists():
      with BACKUP_LOCK:
        api.upload_folder(folder_path=str(d), path_in_repo=f"runs/{RUN}", repo_id=REPO, repo_type="dataset",
                          commit_message=f"backup {RUN} {SESSION}{' final' if final else ''}",
                          ignore_patterns=["*.tmp"])


def mem():
    """System RAM + GPU memory, for the log (the pilot's augmented arm died silently, maybe out of memory)."""
    try:
        kv = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        used = (int(kv["MemTotal"].split()[0]) - int(kv["MemAvailable"].split()[0])) / 2**20
        tot = int(kv["MemTotal"].split()[0]) / 2**20
        g = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                           capture_output=True, text=True).stdout.split()
        return f"[RAM {used:.1f}/{tot:.0f} GB, GPU MB {'/'.join(g)}]"
    except Exception:  # noqa: BLE001
        return "[mem ?]"


def ram_used_gb():
    try:
        kv = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        return (int(kv["MemTotal"].split()[0]) - int(kv["MemAvailable"].split()[0])) / 2**20
    except Exception:  # noqa: BLE001
        return 0.0


def stop_proc(p):
    p.terminate()
    try:
        p.wait(120)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()
    subprocess.run("pkill -9 -f train_arch.py", shell=True)  # leftover worker processes


def final_backup(api):
    """End of session: resume files FIRST (small, most important), then everything; each step retried."""
    d = CODE / "runs" / RUN
    for step in ("resume", "all"):
        for attempt in range(1, 6):
            try:
                if step == "resume":
                    for f in ("last.ckpt", "best.ckpt", "log.jsonl", "meta.json", "tokenizer.json"):
                        if (d / f).exists():
                            api.upload_file(path_or_fileobj=str(d / f), path_in_repo=f"runs/{RUN}/{f}", repo_id=REPO,
                                            repo_type="dataset", commit_message=f"final {f} {SESSION}")
                else:
                    backup(api, final=True)
                log(f"final backup ({step}) ok")
                break
            except Exception as e:  # noqa: BLE001
                log(f"final backup ({step}) attempt {attempt} failed", type(e).__name__, str(e)[:200])
                if (time.time() - T0) / 60 > 715:
                    log("out of session time"); return
                time.sleep(30)


def backup_loop(api, stop):
    while not stop.wait(10 * 60):
        try:
            backup(api)
            write_lock(api, "running")
            log("backup + heartbeat ok")
        except Exception as e:  # noqa: BLE001
            log("backup failed (will retry)", type(e).__name__, str(e)[:200])


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    setup_code()
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    take_lock(api)
    try:
        resume(api)
        prepare_data(api)
        stop = threading.Event()
        threading.Thread(target=backup_loop, args=(api, stop), daemon=True).start()
        d = CODE / "runs" / RUN
        with open(d / "train.stdout.log", "a", encoding="utf-8") as f:
            f.write(f"===== session {SESSION} =====\n")
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
               "src/training/train_arch.py", f"configs/{RUN}.yaml"]
        # Pilot 2026-12-16: the augmented arm stopped silently at update 800 (killed or frozen, no traceback).
        # So: a trainer that crashes, or writes nothing for STALL_MIN, is stopped and restarted from last.ckpt
        # (saved every 250 updates) in the same session, up to 3 restarts; memory use is logged every 5 min.
        crashes, seg = 0, 0
        while True:
            seg += 1
            if os.path.exists(STOP_FILE):
                os.remove(STOP_FILE)
            budget = TRAIN_END_MIN - (time.time() - T0) / 60
            if budget < 20:
                log(f"only {budget:.0f} min left in the session: done"); break
            seg_min = min(SEGMENT_MIN, budget)
            start_at = (d / "train.stdout.log").stat().st_size  # this segment's output starts here
            f = open(d / "train.stdout.log", "a", encoding="utf-8")
            p = subprocess.Popen(cmd, cwd=CODE, env={**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
                                                     "STT_MAX_MINUTES": f"{seg_min:.1f}", "STT_STOP_FILE": STOP_FILE,
                                                     "STT_SKIP_EVAL_ON_STOP": "1"},
                                 stdout=f, stderr=subprocess.STDOUT)
            log(f"segment {seg}: training started (2 GPUs) for {seg_min:.0f} min")
            stalled = False
            while p.poll() is None:
                time.sleep(60)
                m = (time.time() - T0) / 60
                if m > STOP_FILE_MIN and not os.path.exists(STOP_FILE):
                    Path(STOP_FILE).write_text("stop"); log("EMERGENCY: stop file written")
                ram = ram_used_gb()
                if ram > RAM_STOP_GB and not os.path.exists(STOP_FILE):
                    Path(STOP_FILE).write_text("ram"); log(f"MEMORY GUARD: RAM {ram:.1f} GB -> save and restart")
                if m > KILL_MIN:
                    log("EMERGENCY: hard stop; resuming from last.ckpt (<= 250 updates lost)")
                    stop_proc(p)
                    break
                idle = (time.time() - (d / "train.stdout.log").stat().st_mtime) / 60
                if idle > STALL_MIN:
                    log(f"STALL: no training output for {idle:.0f} min; restarting from last.ckpt")
                    stop_proc(p); stalled = True
                    break
                if int(m) % 5 == 0:
                    lines = [l for l in (d / "train.stdout.log").read_text(encoding="utf-8").splitlines()
                             if l.startswith("{")]
                    log(mem(), (lines[-1] if lines else "")[:160])
            f.close()
            with open(d / "train.stdout.log", "rb") as fh:
                fh.seek(start_at)
                tail = fh.read().decode("utf-8", "replace").splitlines()
            done = [json.loads(l) for l in tail if l.startswith('{"done": true')]
            log(f"segment {seg} exit code", p.returncode, mem(), done[-1] if done else "")
            try:  # checkpoints of this segment off the machine right away
                backup(api); log("segment backup ok")
            except Exception as e:  # noqa: BLE001
                log("segment backup failed (the 10-min backup retries)", type(e).__name__, str(e)[:200])
            if (time.time() - T0) / 60 > KILL_MIN:
                break
            if done and p.returncode == 0:
                if done[-1]["updates"] >= MAX_UPDATES:
                    log("RUN COMPLETE"); break
                continue  # planned restart
            crashes += 1
            log(f"trainer ended without finishing{' (stall)' if stalled else ''} (crash {crashes}/{MAX_CRASHES}); "
                "last lines:\n" + "\n".join(tail[-8:]))
            if crashes >= MAX_CRASHES:
                log("too many crashes this session: stopping"); break
        stop.set()
        final_backup(api)
    finally:
        try:
            write_lock(api, "idle")
            log("lock released")
        except Exception as e:  # noqa: BLE001
            log("could not release lock (expires after 45 min)", type(e).__name__)


if __name__ == "__main__" or "get_ipython" in globals():
    main()
