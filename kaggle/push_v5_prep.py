"""Push the V5 Vaani data-prep kernel (CPU only, internet on) as a PRIVATE Kaggle notebook and run it.

    python kaggle/push_v5_prep.py [--no-run]
Uses the existing private datasets <user>/stt60db-code (src + tokenizer) and <user>/stt60db-hfkey (HF token).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from push_v4 import KG, user  # noqa: E402

u = user()
d = ROOT / "kaggle" / "build_v5" / "prep_kernel"
shutil.rmtree(d, ignore_errors=True)
d.mkdir(parents=True)
src = (ROOT / "kaggle" / "v5_vaani_prep_kernel.py").read_text(encoding="utf-8")
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": src.splitlines(keepends=True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(d / "prep.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{u}/stt60db-v5-vaani-prep", "title": "stt60db-v5-vaani-prep", "code_file": "prep.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
    "enable_internet": True, "dataset_sources": [f"{u}/stt60db-code", f"{u}/stt60db-hfkey"],
    "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
subprocess.run(KG + ["kernels", "push", "-p", str(d)] + (["--no-run"] if "--no-run" in sys.argv else []), check=True)
