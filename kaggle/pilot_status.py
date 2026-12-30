"""Print a short status of the Kaggle V4 pilots (from the HF backups), the Kaggle kernel and the HF upload."""
import json, subprocess, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts")
import hf_upload_v2 as H
from huggingface_hub import hf_hub_download
tok = H.hf_token()
st = subprocess.run([sys.executable, "kaggle/kg.py", "kernels", "status", "srashtiagrawal0810/stt60db-v4-pilot"],
                    capture_output=True, text=True).stdout.strip().split('"')[-2]
print(time.strftime("%H:%M"), "kaggle:", st)
for arm in ("v4_pilot_noaug", "v4_pilot_aug"):
    try:
        p = hf_hub_download(H.REPO, f"runs/v4_pilot/{arm}/log.jsonl", repo_type="dataset", token=tok, force_download=True)
        L = [json.loads(l) for l in open(p, encoding="utf-8")]
    except Exception as e:
        print(arm, "no backup yet"); continue
    tr = [d for d in L if "loss" in d and "update" in d]
    ev = {d["eval_update"]: d["eval"] for d in L if "eval_update" in d}
    t = tr[-1]
    left = (2000 - t["update"]) * t["sec_per_update"] / 60
    print(f"{arm}: update {t['update']}/2000, loss {t['loss']:.2f}, {t['sec_per_update']:.2f} s/upd, ~{left:.0f} min training left (backup lag <=20 min)")
    if ev:
        u = max(ev); e = ev[u]
        print("   last eval u%d WER: " % u + " | ".join(
            s.replace("v3_eval_", "") + " " + " ".join(f"{k} {v['wer']:.2f}" for k, v in e[s]["rnnt"]["per_language"].items() if v["clips"])
            for s in ("v3_eval_vaani", "v3_eval_nisp", "v1_val")))
m2 = {d["eval_update"]: d["eval"] for d in map(json.loads, open("experiments/v3_zf2/m2_v3_r1_20261215/run/log.jsonl", encoding="utf-8")) if "eval_update" in d}
up = [l for l in open("experiments/v4/hf_upload_run.log", encoding="utf-8") if '"path"' in l]
print(f"hf upload: {len(set(json.loads(l)['path'] for l in up))} chunks logged of 60, last {json.loads(up[-1])['time']} {json.loads(up[-1])['path']}")
