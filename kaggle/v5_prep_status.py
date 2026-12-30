"""Status of the V5 Vaani prep kernel: Kaggle state + shards finished on HF + accepted hours so far."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hf_upload_v2 as H  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

st = subprocess.run([sys.executable, str(ROOT / "kaggle" / "kg.py"), "kernels", "status",
                     "srashtiagrawal0810/stt60db-v5-vaani-prep"], capture_output=True, text=True).stdout.strip()
print(time.strftime("%H:%M"), st.splitlines()[-1] if st else "no status")
api = HfApi(token=H.hf_token())
files = api.list_repo_files(H.REPO, repo_type="dataset")
lists = [f for f in files if f.startswith("v5/vaani_add/lists/")]
print(f"shards done: {len(lists)} / 29")
if "v5/vaani_add/SUMMARY.json" in files:
    print("COMPLETE: summary uploaded")
