"""Owner-approved 2026-12-11: download HF dataset Nishanth0408/commonvoice-indian_accent (CC0, CV v21, 9 parquet
files, 4.12 GB) to C:/STT-60db-data-c/raw/en_cv21_india_hf/parquet. Resumes with HTTP Range; verifies sizes."""
import time, requests, json
from pathlib import Path
REPO = "https://huggingface.co/datasets/Nishanth0408/commonvoice-indian_accent/resolve/main/"
OUT = Path("C:/STT-60db-data-c/raw/en_cv21_india_hf/parquet")
SIZES = {f"data/train-0000{i}-of-00009.parquet": s for i, s in enumerate(
    [481515909, 469394607, 480739959, 474195990, 470480909, 496929003, 483596768, 411014117, 357098816])}
t0 = time.time()
for rel, size in SIZES.items():
    dst = OUT / rel.split("/")[-1]; part = dst.with_suffix(".part")
    if dst.exists() and dst.stat().st_size == size: print("have", dst.name, flush=True); continue
    for attempt in range(40):
        have = part.stat().st_size if part.exists() else 0
        if have == size: break
        try:
            r = requests.get(REPO + rel, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=60)
            if have and r.status_code != 206: raise IOError(f"status {r.status_code}")
            r.raise_for_status()
            with open(part, "ab") as f:
                for c in r.iter_content(1 << 20): f.write(c)
        except Exception as e:
            print(f"  retry {attempt+1} {dst.name} at {have}: {type(e).__name__}", flush=True); time.sleep(min(60, 5 * (attempt + 1)))
    assert part.stat().st_size == size, f"{dst.name} size mismatch"
    part.replace(dst); print(f"done {dst.name} {size/1e6:.0f} MB  +{(time.time()-t0)/60:.1f} min", flush=True)
print("ALL DONE", flush=True)
