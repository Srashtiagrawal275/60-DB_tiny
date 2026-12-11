"""Build kaggle/stt_conformer_kaggle.ipynb: one self-contained Kaggle notebook (data prep + GPU training).

The project code (src/, needed scripts, configs, tests), the frozen pilot splits (slimmed to the fields the
pipeline uses) and the baseline's logs are embedded as a base64 zip, so only the .ipynb has to be uploaded.
Secrets are NEVER embedded (.env is not read); the notebook gets HF_TOKEN from Kaggle Secrets.
Re-run this script whenever the code changes.

Usage: python kaggle/build_notebook.py
"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle" / "stt_conformer_kaggle.ipynb"

SCRIPTS = ["phase2_download.py", "phase2_fetch_subset.py", "phase2_build_manifest.py", "phase2_make_splits.py",
           "phase3_pack_audio.py", "kaggle_extend_train.py", "phase4_compare.py", "run_tests_py310.py"]
KEEP_TRAINVAL = ["id", "source", "language", "source_split", "parquet", "row", "group", "text", "text_key",
                 "duration", "rms_dbfs", "audio_sha1"]
KEEP_TEST = ["id", "source", "language", "parquet", "row", "group", "text_key", "duration", "audio_sha1"]


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        files = sorted(ROOT.glob("src/**/*.py")) + sorted(ROOT.glob("configs/*.yaml")) + \
            sorted(ROOT.glob("tests/*.py")) + [ROOT / "scripts" / s for s in SCRIPTS]
        for p in files:
            assert ".env" not in p.name
            z.write(p, p.relative_to(ROOT).as_posix())
        for name, keep in (("train", KEEP_TRAINVAL), ("val", KEEP_TRAINVAL), ("test", KEEP_TEST)):
            rows = [json.loads(l) for l in open(ROOT / f"data/splits/{name}.jsonl", encoding="utf-8")]
            z.writestr(f"data/splits/{name}.jsonl", "".join(
                json.dumps({k: r[k] for k in keep if k in r}, ensure_ascii=False) + "\n" for r in rows))
        for p in ("data/splits/test_FROZEN.sha256", "data/splits/split_summary.json",
                  "experiments/phase4/run1_small/run_meta.json", "experiments/phase4/run1_small/train_log.jsonl"):
            z.write(ROOT / p, p)
    return base64.b64encode(buf.getvalue()).decode()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


INTRO = r"""
# Streaming STT (Hindi / English / Hinglish): data preparation + Conformer training on a Kaggle GPU

This notebook:
1. downloads the pilot data from Hugging Face **plus extra training data** (Kaggle's network is fast),
2. checks that the **frozen validation set and pilot training clips are byte-identical** to the laptop's (audio hashes),
3. adds extra **training** clips with the same quality and leakage rules (no speaker / show / audio / transcript from validation or test),
4. trains the **causal streaming Conformer-CTC, 28 MB** (`c_s`, 7.4 M parameters) on the GPU,
5. compares it with the baseline (DS-CNN+GRU, 1.9 MB) on the same validation set.

The **test set is never used** here. All weights start random (no pretrained models).

## One-time setup
1. Kaggle account with a **verified phone number** (needed for GPU and internet).
2. **Hugging Face read token** from an account that has accepted the `ai4bharat/Shrutilipi` terms.
   In the notebook editor: **Add-ons → Secrets → Add secret**, label `HF_TOKEN`, then tick it for this notebook.
3. **Settings** (right panel): *Accelerator* = **GPU T4 x2** (or P100) · *Internet* = **On**.

## Running
* Click **Save Version → Save & Run All (Commit)**. It runs in the background for up to 12 h; you can close the browser.
  The first session spends roughly 30–60 min on data preparation, then trains until ~45 min before the 12 h limit,
  saving a checkpoint every 1,000 updates.
* **To continue training in a new session:** *Add Input → Your Work →* this notebook's latest output, then
  **Save & Run All** again. The notebook finds the prepared data and the checkpoint and resumes automatically
  (data preparation is skipped).
* Results: `runs/<run>/train_log.jsonl`, `best.ckpt`, `best_model_fp32.pt` (weights only), `best_val_hyps.json`.

Kaggle gives about 30 GPU hours per week (check your quota). Output is limited to 20 GB; the prepared audio
(~17 GB for the default ~145 h) is kept in the output so later sessions don't download it again.
"""

SETTINGS = r"""
# ---- settings ----------------------------------------------------------------------------------
import os, time
T0 = time.time()
SESSION_HOURS = 12.0     # Kaggle session limit
SAFETY_MIN = 45          # stop training this long before the limit (final eval, checkpoint, saving output)
# extra TRAINING files per source, picked with a fixed seed (validation/test files are always excluded)
#   People's Speech ~7.2 h/file, Shrutilipi Hindi ~7 h/file, MUCS Hinglish ~3.9 h/file (22 extra files max)
EXTRA_TRAIN_FILES = {"en_peoples_speech": 6, "hi_shrutilipi": 7, "hien_mucs": 11}   # ~ +135 h -> ~145 h total
TRAIN_NAME = "kaggle_train_v1"          # change if you change EXTRA_TRAIN_FILES (new data = new name)
RUN_NAME = "conformer_c_s_kaggle_v1"
RUN_TESTS = True                        # unit tests (~1-2 min CPU) before training

WORK = "/kaggle/working"
CODE = f"{WORK}/stt"                    # project code (unpacked below)
DATA_ROOT = "/tmp/stt-data"             # raw downloads: scratch disk, not saved
PACKED = f"{WORK}/packed"               # prepared audio: saved in the output for later sessions
"""

ENV = r"""
# ---- environment checks ----------------------------------------------------------------------------
import shutil, subprocess, sys, importlib.util
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout or "NO GPU: set Accelerator = GPU in Settings")
for p in ("/kaggle/working", "/tmp"):
    du = shutil.disk_usage(p)
    print(f"{p}: {du.free / 2**30:.0f} GB free of {du.total / 2**30:.0f} GB")
missing = [m for m, pkg in (("dotenv", "python-dotenv"), ("soxr", "soxr"), ("soundfile", "soundfile"))
           if importlib.util.find_spec(m) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    *[{"dotenv": "python-dotenv"}.get(m, m) for m in missing]], check=True)
import torch, torchaudio, pyarrow, huggingface_hub
print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchaudio", torchaudio.__version__,
      "| cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU not enabled: Settings -> Accelerator -> GPU T4 x2"


def run(cmd, log=None):
    # run a shell command inside the project folder, stream its output, fail loudly on error
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen(cmd, shell=True, cwd=CODE, env=env, text=True, bufsize=1,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    f = open(log, "a", encoding="utf-8") if log else None
    for line in p.stdout:
        print(line, end="")
        if f:
            f.write(line)
            f.flush()
    if p.wait():
        raise RuntimeError(f"command failed (exit {p.returncode}): {cmd}")
"""

UNPACK = r"""
# ---- unpack the project code + frozen splits (auto-generated by kaggle/build_notebook.py) -------------
import base64, io, zipfile, re
zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(BUNDLE.split())))).extractall(CODE)
cfg_path = f"{CODE}/configs/data.yaml"
txt = open(cfg_path, encoding="utf-8").read()
txt = re.sub(r'(?m)^data_root: .*$', f'data_root: "{DATA_ROOT}"', txt)
open(cfg_path, "w", encoding="utf-8").write(txt)
os.makedirs(DATA_ROOT, exist_ok=True)
os.makedirs(PACKED, exist_ok=True)
if not os.path.islink(f"{DATA_ROOT}/packed"):
    os.symlink(PACKED, f"{DATA_ROOT}/packed")           # training reads <data_root>/packed
print("code unpacked to", CODE, "| data_root ->", DATA_ROOT, "| packed ->", PACKED)
"""

RESUME = r"""
# ---- reuse prepared data / checkpoints from an earlier session (attached via Add Input) --------------
import glob
prev_data = sorted(glob.glob(f"/kaggle/input/**/packed/{TRAIN_NAME}.jsonl", recursive=True))
if prev_data and not os.path.exists(f"{PACKED}/{TRAIN_NAME}.jsonl"):
    src = os.path.dirname(prev_data[-1])
    print("copying prepared data from", src, "(a few minutes)")
    shutil.copytree(src, PACKED, dirs_exist_ok=True)
prev_runs = sorted(glob.glob(f"/kaggle/input/**/runs/{RUN_NAME}/last.ckpt", recursive=True))
run_dir = f"{WORK}/runs/{RUN_NAME}"
if prev_runs and not os.path.exists(f"{run_dir}/last.ckpt"):
    src = os.path.dirname(prev_runs[-1])
    print("resuming run from", src)
    shutil.copytree(src, run_dir, dirs_exist_ok=True)
    for extra in glob.glob(os.path.join(os.path.dirname(src), "*.log")):
        shutil.copy(extra, f"{WORK}/runs/")
HAVE_DATA = all(os.path.exists(f"{PACKED}/{n}.jsonl") for n in (TRAIN_NAME, "pilot_v2_val"))
print("prepared data present:", HAVE_DATA, "| checkpoint present:", os.path.exists(f"{run_dir}/last.ckpt"))
"""

PREP = r"""
# ---- data preparation (skipped when prepared data was found) ----------------------------------------
import json
if not HAVE_DATA:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        raise RuntimeError("Add the Hugging Face token as Kaggle secret HF_TOKEN (Add-ons -> Secrets)") from e
    extra = " ".join(f"{k}={v}" for k, v in EXTRA_TRAIN_FILES.items())
    run(f"python scripts/kaggle_extend_train.py --out data/splits_kaggle --extra {extra}")
    run("python scripts/phase3_pack_audio.py data/splits_kaggle/val.jsonl pilot_v2_val")
    val_meta = json.load(open(f"{PACKED}/pilot_v2_val.meta.json"))
    # same validation set as the laptop runs: 1,932 clips, 3.343 h
    assert val_meta["clips"] == 1932 and abs(val_meta["hours"] - 3.343) < 0.002, val_meta
    run(f"python scripts/phase3_pack_audio.py data/splits_kaggle/train.jsonl {TRAIN_NAME}")
    shutil.copy(f"{CODE}/data/splits_kaggle/extend_summary.json", f"{PACKED}/{TRAIN_NAME}.extend_summary.json")
    shutil.rmtree(f"{DATA_ROOT}/raw", ignore_errors=True)  # raw downloads no longer needed
print(json.dumps(json.load(open(f"{PACKED}/{TRAIN_NAME}.meta.json")), indent=1))
summ = f"{PACKED}/{TRAIN_NAME}.extend_summary.json"
if os.path.exists(summ):
    s = json.load(open(summ))
    print("training hours  frozen pilot:", s["frozen_train_hours"], "| added:", s["new_train_hours"],
          "| total:", s["total_train_hours"])
    print("new clips removed:", s["rejects"])
print(f"prepared data size: {sum(os.path.getsize(p) for p in glob.glob(PACKED + '/*')) / 2**30:.1f} GB (output limit 20 GB)")
"""

TESTS = r"""
if RUN_TESTS:
    run("python scripts/run_tests_py310.py")
"""

TRAIN = r"""
# ---- training (resumes automatically from runs/<RUN_NAME>/last.ckpt) ---------------------------------
import yaml
cfg = yaml.safe_load(open(f"{CODE}/configs/train_kaggle_conformer.yaml", encoding="utf-8"))
cfg["train"], cfg["out_dir"] = TRAIN_NAME, run_dir
cfg["max_minutes"] = max(5, int(SESSION_HOURS * 60 - (time.time() - T0) / 60 - SAFETY_MIN))
os.makedirs(f"{WORK}/runs", exist_ok=True)
cfg_used = f"{WORK}/runs/{RUN_NAME}.config.yaml"
yaml.safe_dump(cfg, open(cfg_used, "w", encoding="utf-8"), sort_keys=False)
print(f"training for at most {cfg['max_minutes']} min in this session")
run(f"python -m src.training.train {cfg_used}", log=f"{WORK}/runs/{RUN_NAME}.log")
"""

RESULTS = r"""
# ---- results: same validation set, best checkpoint of each run ----------------------------------------
run(f"python scripts/phase4_compare.py experiments/phase4/run1_small {run_dir}")
logs = [json.loads(l) for l in open(f"{run_dir}/train_log.jsonl", encoding="utf-8") if '"eval_update"' in l]
print("\nvalidation CER per language over training:")
for e in logs:
    print(f"  update {e['eval_update']:>6}  " + "  ".join(f"{k} {v['cer']:.1%}" for k, v in e["per_language"].items())
          + f"  | macro CER {e['macro']['cer']:.1%}  WER {e['macro']['wer']:.1%}")

# weights-only copy of the best model (this is the real model size; best.ckpt also holds optimizer state)
ck = torch.load(f"{run_dir}/best.ckpt", map_location="cpu", weights_only=False)
torch.save({"model": ck["model"], "preset": ck["preset"], "model_family": ck["model_family"],
            "n_mels": ck["n_mels"]}, f"{run_dir}/best_model_fp32.pt")
print(f"\nbest_model_fp32.pt: {os.path.getsize(f'{run_dir}/best_model_fp32.pt') / 2**20:.1f} MB")

hyps = json.load(open(f"{run_dir}/best_val_hyps.json", encoding="utf-8"))
shown = set()
print("\nexample transcripts (best checkpoint):")
for h in hyps:
    if h["lang"] in shown:
        continue
    shown.add(h["lang"])
    print(f"[{h['lang']}] REF: {h['ref']}\n{'':>{len(h['lang']) + 3}}HYP: {h['hyp']}\n")
"""


def main():
    b = bundle()
    lines = "\n".join(b[i:i + 4000] for i in range(0, len(b), 4000))
    cells = [md(INTRO), code(SETTINGS), code(ENV),
             md("## Project code bundle\nAuto-generated by `kaggle/build_notebook.py`: project code, configs, tests and the "
                "frozen pilot splits as a zip. **Do not edit**; rebuild the notebook instead."),
             code(f'BUNDLE = """\n{lines}\n"""'), code(UNPACK),
             md("## Prepared data and checkpoints from earlier sessions"), code(RESUME),
             md("## Data preparation\nDownloads and verifies the frozen pilot files, adds extra training files, "
                "and packs everything into fast-loading audio files. Skipped when prepared data was found."),
             code(PREP), md("## Unit tests"), code(TESTS),
             md("## Training: Conformer-CTC c_s (28 MB)"), code(TRAIN),
             md("## Results vs baseline (same validation set)"), code(RESULTS)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.1f} MB, bundle {len(b) / 2**20:.1f} MB base64)")


if __name__ == "__main__":
    main()
