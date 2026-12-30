"""Build the code bundle, upload it as a PRIVATE Kaggle dataset, and push the V4 pilot kernel (GPU T4 x2, internet on).

    python kaggle/push_v4.py code            build + create/version dataset <user>/stt60db-code
    python kaggle/push_v4.py kernel [--run]  push kernel <user>/stt60db-v4-pilot (saved without running unless --run)

No secret is bundled: .env is never read except by kaggle/kg.py for the Kaggle CLI credentials; HF_TOKEN reaches the
kernel only through Kaggle Secrets.
"""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kaggle" / "build_v4"
KG = [sys.executable, str(ROOT / "kaggle" / "kg.py")]


def user():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition("=")
        if k.strip() == "KAGGLE_USERNAME":
            return v.strip().strip('"').strip("'")
    sys.exit("KAGGLE_USERNAME missing in .env")


def bundle(dst):
    files = [p for p in ROOT.glob("src/**/*") if p.is_file() and "__pycache__" not in p.parts]
    files += [ROOT / "configs" / n for n in ("model_zipformer2.yaml", "v4_pilot_noaug.yaml", "v4_pilot_aug.yaml", "v4_full.yaml")]
    files += [ROOT / "tokenizers" / "cp_test4_v1.json"]
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    print(f"code.zip: {len(files)} files, {dst.stat().st_size / 1e6:.2f} MB")


def push_code():
    u = user()
    d = BUILD / "code"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    bundle(d / "code.zip")
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": "stt60db-code", "id": f"{u}/stt60db-code", "licenses": [{"name": "other"}]}), encoding="utf-8")
    exists = subprocess.run(KG + ["datasets", "status", f"{u}/stt60db-code"], capture_output=True, text=True)
    if exists.returncode == 0 and "ready" in exists.stdout.lower():
        subprocess.run(KG + ["datasets", "version", "-p", str(d), "-m", "update code"], check=True)
    else:
        subprocess.run(KG + ["datasets", "create", "-p", str(d)], check=True)  # private by default


def push_kernel(run, full=False):
    u = user()
    name, script = ("stt60db-v4-full", "v4_full_kernel.py") if full else ("stt60db-v4-pilot", "v4_kernel.py")
    d = BUILD / ("kernel_full" if full else "kernel")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    src = (ROOT / "kaggle" / script).read_text(encoding="utf-8")
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": src.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    (d / "v4_kernel.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{u}/{name}", "title": name, "code_file": "v4_kernel.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{u}/stt60db-code", f"{u}/stt60db-hfkey"], "competition_sources": [],
        "kernel_sources": []}, indent=1), encoding="utf-8")
    cmd = KG + ["kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"] + ([] if run else ["--no-run"])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "code":
        push_code()
    elif what == "kernel":
        push_kernel("--run" in sys.argv, "--full" in sys.argv)
