"""Read-only: on MUCS test, does each model write English words in Latin? (ref vs hyp Latin-letter share)"""
import sys, re, random
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import rc_d6_svarah_eval as E
tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json"); feat = E.LogMel(80).to(E.DEV)
ds = E.PackedAudio(Path("D:/STT-60db-data/packed"), "v1_test_mucs")
lat = lambda t: len(re.findall("[A-Za-z]", t)); dev = lambda t: len(re.findall("[\u0900-\u097f]", t))
def cat(t):
    w = t.split(); f = sum(1 for x in w if re.search("[A-Za-z]", x)) / max(len(w), 1)
    return "only-Devanagari" if f == 0 else "mostly-English" if f >= .7 else "mixed"
idx = {c: [i for i, it in enumerate(ds.items) if cat(it["text"]) == c] for c in ["only-Devanagari", "mixed", "mostly-English"]}
rng = random.Random(5); idx = {c: rng.sample(v, min(120, len(v))) for c, v in idx.items()}
for name, p in {"D4": "d4_lr1e-4", "D6": "d6_cv_english", "D8a": "d8a_cvhi"}.items():
    ck = torch.load(ROOT / "experiments/rootcause" / p / "ckpt_u003000.ckpt", map_location="cpu", weights_only=False)
    m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
    for c, ii in idx.items():
        rl = rd = hl = hd = 0
        for i in ii:
            ref = ds.items[i]["text"]
            with torch.no_grad():
                f = feat(torch.from_numpy(ds.wav(i).astype(np.float32))[None].to(E.DEV))
                lg, _ = m(f, torch.tensor([f.size(1)], device=E.DEV))
            b = lg[0].argmax(-1).tolist(); hyp = "".join(tok.itos[x] for j, x in enumerate(b) if x and (j == 0 or x != b[j-1]))
            rl += lat(ref); rd += dev(ref); hl += lat(hyp); hd += dev(hyp)
        print(f"{name:4s} {c:16s} n={len(ii):3d}  reference Latin {100*rl/(rl+rd):5.1f}%   model output Latin {100*hl/max(hl+hd,1):5.1f}%", flush=True)
