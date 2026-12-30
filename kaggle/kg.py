"""Run the Kaggle CLI with credentials from the project .env (never printed, never written elsewhere).

    python kaggle/kg.py <kaggle cli args...>      e.g.  python kaggle/kg.py datasets list --mine
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    k, sep, v = line.partition("=")
    k = k.strip()
    if sep and k.startswith("KAGGLE_") and v.strip():
        os.environ[k] = v.strip().strip('"').strip("'")
exe = Path(sys.executable).parent / "Scripts" / "kaggle.exe"
cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "kaggle.cli"]
sys.exit(subprocess.call(cmd + sys.argv[1:]))
