"""Read-only check (2026-12-11): can training read audio stored on C: from a training list that also uses D:?

Writes ONLY to a temporary folder on C: (argv[1]); reads D: without modifying it. Nothing on D: is written.
Simulates the planned layout: old audio stays in D:/STT-60db-data/packed, new audio is packed on C:, and one
index-only training list names each item's audio set by absolute path ("pcm_set").
Exercises the real code: PackedAudio (incl. min/max filters), duration_batches, bucket_batches, estimate_cmvn,
collate, LogMel, HybridRNNTCTC h_v1_4x forward + CTC loss + backward under AMP, evaluate(), and the direct
`d / f"{pcm_set}.pcm"` join used by older scripts.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel
from src.data.packed import (PackedAudio, bucket_batches, collate, duration_batches, estimate_cmvn,
                             feature_lengths)
from src.evaluation.evaluate import evaluate
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC
from src.text.tokenizer import Tokenizer

D_PACKED = Path("D:/STT-60db-data/packed")
SRC = "v1_e2_train_clean"
tmp = Path(sys.argv[1]).resolve()
c_audio, c_lists = tmp / "c_audio", tmp / "c_lists"
c_audio.mkdir(parents=True, exist_ok=True); c_lists.mkdir(parents=True, exist_ok=True)
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info, flush=True)

# 0. pure path rule
j = D_PACKED / ("C:/x y/new_set" + ".pcm")
check("pathlib join D-dir / absolute C path -> C path", str(j).replace("\\", "/") == "C:/x y/new_set.pcm", str(j))

# 1. take 60 clips per language-ish from the D: source (read-only)
src_items = [json.loads(l) for l in open(D_PACKED / f"{SRC}.jsonl", encoding="utf-8")]
src_pcm = np.memmap(D_PACKED / f"{SRC}.pcm", dtype="<i2", mode="r")
pick = src_items[::40][:80]
d_part, c_part = pick[:40], pick[40:]

# 2. "new data" packed on C: (copy of 40 clips' audio)
new_set = (c_audio / "xdrive_new").as_posix()          # absolute, no extension (code appends .pcm)
off, c_items = 0, []
with open(new_set + ".pcm", "wb") as f:
    for it in c_part:
        a = np.asarray(src_pcm[it["offset"]: it["offset"] + it["n"]], dtype="<i2")
        f.write(a.tobytes())
        c_items.append({**it, "offset": off, "pcm_set": new_set, "orig_offset": it["offset"]}); off += it["n"]
d_items = [{**it, "pcm_set": (D_PACKED / SRC).as_posix(), "orig_offset": it["offset"]} for it in d_part]
mix = d_items + c_items
with open(c_lists / "xdrive_mix.jsonl", "w", encoding="utf-8") as f:
    for it in mix: f.write(json.dumps(it, ensure_ascii=False) + "\n")

# 3. loader reads both drives, bit-identical to the original audio
ds = PackedAudio(c_lists, "xdrive_mix")
check("list has no own .pcm (index-only)", ds.pcm is None)
same = all(np.array_equal(ds.wav(i), np.asarray(src_pcm[it["orig_offset"]: it["orig_offset"] + it["n"]],
                                                 dtype=np.float32) / 32768.0) for i, it in enumerate(ds.items))
check("audio from D: and C: bit-identical to source", same, f"{len(ds)} clips, sets={sorted(ds._pcms)}")
check("both drives opened", {k[:1].upper() for k in ds._pcms} == {"C", "D"})
ds_f = PackedAudio(c_lists, "xdrive_mix", max_seconds=20.0, min_seconds=0.5)
check("min/max filter path", 0 < len(ds_f) <= len(ds), f"{len(ds_f)} kept")

# 4. older-script pattern: d / f"{pcm_set}.pcm"
direct = np.memmap(c_lists / f"{new_set}.pcm", dtype="<i2", mode="r")
check("direct memmap join (old scripts)", direct.shape[0] == off)

# 5. batching, CMVN, collate, features, model step, evaluate
tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
mcfg = yaml.safe_load(open(ROOT / "configs/model_hybrid.yaml", encoding="utf-8"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
b1 = duration_batches(ds_f, 144, shuffle=True, seed=1); b2 = bucket_batches(ds_f, 144, 2048, seed=1)
check("duration_batches / bucket_batches", sum(map(len, b1)) == len(ds_f) == sum(map(len, b2)))
feat = LogMel(80)
mean, std = estimate_cmvn(ds_f, feat, max_clips=50, seed=0)
check("estimate_cmvn finite", bool(torch.isfinite(mean).all() and torch.isfinite(std).all()))
feat = feat.to(dev)
model = HybridRNNTCTC(80, len(tok), **mcfg["presets"]["h_v1_4x"]).to(dev); model.set_cmvn(mean, std)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
for bi, b in enumerate(b1[:3]):
    wav, wl, tg, tl, _ = collate(ds_f, b, tok)
    with torch.autocast(device_type="cuda", enabled=dev == "cuda"):
        fe = feat(wav.to(dev)); fl = feature_lengths(wl).to(dev)
        parts = model.loss(fe, fl, tg.to(dev), tl.to(dev), 0.0, 1.0)
    loss = parts["total"]; scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad()
    srcs = {ds_f.items[i]["pcm_set"][:1] for i in b}
    check(f"train step {bi} ({dev}, AMP)", bool(torch.isfinite(loss)), f"loss {loss.item():.3f}, drives {sorted(srcs)}")
r = evaluate(model, feat, ds_f, tok, dev)
check("evaluate() on the mixed list", "macro" in r, f"macro CER {r['macro']}")
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED", flush=True)
sys.exit(0 if ok else 1)
