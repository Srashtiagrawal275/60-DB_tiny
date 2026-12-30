"""Status of the V4 full run: Kaggle kernel state, HF lock/heartbeat, latest training line, evals, checkpoints on HF.
    python kaggle/full_status.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hf_upload_v2 as H  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

M2 = {"v3_eval_vaani": {"hi": 0.40, "hi-en": 0.44, "en": 0.48}, "v3_eval_nisp": {"hi": 0.60, "en": 0.75},
      "v1_val": {"hi": 0.82, "hi-en": 0.57, "en": 0.98}}  # Model 2 u4000 RNN-T WER


def main():
    k = subprocess.run([sys.executable, str(ROOT / "kaggle/kg.py"), "kernels", "status",
                        "srashtiagrawal0810/stt60db-v4-full"], capture_output=True, text=True).stdout.strip()
    print(time.strftime("%H:%M"), "kaggle:", k.splitlines()[-1] if k else "?")
    api = HfApi(token=H.hf_token())
    files = {f for f in api.list_repo_files(H.REPO, repo_type="dataset") if f.startswith("runs/v4_full/")}

    def get(name):
        if f"runs/v4_full/{name}" not in files:
            return None
        return Path(hf_hub_download(H.REPO, f"runs/v4_full/{name}", repo_type="dataset", token=api.token,
                                    force_download=True)).read_text(encoding="utf-8")
    lock = get("LOCK.json")
    if lock:
        r = json.loads(lock)
        print(f"lock: {r['state']}, heartbeat {(time.time() - r['time']) / 60:.0f} min ago")
    ck = sorted(f.split("/")[-1] for f in files if f.endswith(".ckpt"))
    print("checkpoints on HF:", ck or "none yet")
    log = get("log.jsonl")
    if not log:
        print("no training log on HF yet (data preparation, or first backup not done)")
        return
    recs = [json.loads(l) for l in log.splitlines() if l.strip()]
    tr = [r for r in recs if "loss" in r]
    if tr:
        r = tr[-1]
        left = (36200 - r["update"]) * r["sec_per_update"] / 3600
        print(f"update {r['update']}/36200, loss {r['loss']}, {r['sec_per_update']} s/update, lr {r['lr']}, "
              f"~{left:.1f} h of training left")
    for e in [r for r in recs if "eval_update" in r][-2:]:
        parts = []
        for s, langs in M2.items():
            w = e["eval"][s]["rnnt"]["per_language"]
            parts.append(s.replace("v3_eval_", "") + " " + " ".join(
                f"{l} {w[l]['wer']:.2f}({w[l]['wer'] - langs[l]:+.2f})" for l in langs))
        print(f"eval u{e['eval_update']} WER (vs Model 2 u4000): " + " | ".join(parts))


if __name__ == "__main__":
    main()
