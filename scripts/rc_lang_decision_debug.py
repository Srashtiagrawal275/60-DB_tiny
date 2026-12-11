"""Read-only debug of the model's IMPLICIT language decision (owner request 2026-12-10). No training.

The model has no language-ID head: each 40 ms output frame chooses among Latin + Devanagari symbols in one softmax.
Tests on existing checkpoints (D4, D6, D8a u3000), 60 clips/pairs per condition, seeded:
 T1 splice: A+B concatenated (0.3 s silence between). Script of the decoded output per half (split at the junction
    frame). Pairs: KB-hi + NPTEL-en, NPTEL-en + KB-hi, CVhi + CVen, CVen + CVhi (same channel, different language),
    CVhi + CVhi (control). Good language decision = each half follows its OWN language.
 T2 channel-only: the non-speech parts only (frames below the 20th energy percentile, concatenated) of NPTEL-en,
    KB-hi, CV-en, CV-hi clips -> which script does the model emit on pure background? (a listening model should emit
    mostly blank / no consistent language)
 T3 level/time-reversal sanity: script of output on time-reversed speech (language-shaped but unintelligible).
Output: experiments/rootcause/lang_decision_debug.json
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rc_d6_svarah_eval as E  # noqa: E402

CK = {"D4": "experiments/rootcause/d4_lr1e-4", "D6": "experiments/rootcause/d6_cv_english",
      "D8a": "experiments/rootcause/d8a_cvhi"}
N, SR = 60, 16000


def script_of(ids, tok):
    lat = sum(1 for i in ids if tok.itos[i].isascii() and tok.itos[i].isalpha())
    dev = sum(1 for i in ids if "ऀ" <= tok.itos[i][:1] <= "ॿ")
    return lat, dev


def pct_latin(rows):
    lat = sum(r[0] for r in rows); dev = sum(r[1] for r in rows)
    return round(100 * lat / max(lat + dev, 1), 1)


@torch.no_grad()
def decode_ids(model, feat, wav):
    f = feat(torch.from_numpy(wav)[None].to(E.DEV))
    lg, ol = model(f, torch.tensor([f.size(1)], device=E.DEV))
    best = lg[0].argmax(-1).tolist()
    return best, f


def main():
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    feat = E.LogMel(80).to(E.DEV)
    vc = E.PackedAudio(packed, "v1_val_clean")
    cvh = E.PackedAudio(packed, "v1_cv27_hi_test")
    cve = E.PackedAudio(packed, "v1_cv27_india_dev")
    rng = random.Random(11)
    pick = lambda ds, f: rng.sample([i for i, it in enumerate(ds.items) if f(it) and 2 * SR <= it["n"] <= 8 * SR], N)
    src = {"KB-hi": (vc, pick(vc, lambda it: it["language"] == "hi")),
           "NPTEL-en": (vc, pick(vc, lambda it: it["language"] == "en")),
           "CV-hi": (cvh, pick(cvh, lambda it: True)), "CV-en": (cve, pick(cve, lambda it: True))}
    wav = lambda s, k: src[s][0].wav(src[s][1][k]).astype(np.float32)
    gap = np.zeros(int(0.3 * SR), np.float32)
    pairs = [("KB-hi", "NPTEL-en"), ("NPTEL-en", "KB-hi"), ("CV-hi", "CV-en"), ("CV-en", "CV-hi"), ("CV-hi", "CV-hi")]
    out = {"n_per_condition": N, "results": {}}
    for name, path in CK.items():
        ck = torch.load(ROOT / path / "ckpt_u003000.ckpt", map_location="cpu", weights_only=False)
        m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
        R = {}
        for a, b in pairs:
            first, second = [], []
            for k in range(N):
                wa, wb = wav(a, k), wav(b, (k + 7) % N if a == b else k)
                ids, _ = decode_ids(m, feat, np.concatenate([wa, gap, wb]))
                cut = int(round((len(wa) + len(gap) / 2) / SR / 0.04))   # 40 ms output frames
                first.append(script_of([i for i in ids[:cut] if i], tok))
                second.append(script_of([i for i in ids[cut:] if i], tok))
            R[f"T1 {a} + {b}"] = {"latin_pct_first_half": pct_latin(first), "latin_pct_second_half": pct_latin(second)}
        for s in src:
            bg, rv, sp = [], [], []
            for k in range(N):
                w = wav(s, k)
                ids, f = decode_ids(m, feat, w)
                sp.append(script_of([i for i in ids if i], tok))
                e = f[0].mean(1).cpu().numpy()
                fr = np.where(e < np.percentile(e, 20))[0]
                segs = [w[j * 160: j * 160 + 400] for j in fr]
                if len(segs) >= 40:
                    bgw = np.concatenate(segs)
                    ids_bg, _ = decode_ids(m, feat, bgw)
                    nz = [i for i in ids_bg if i]
                    bg.append((*script_of(nz, tok), len(nz), len(ids_bg)))
                ids_r, _ = decode_ids(m, feat, w[::-1].copy())
                rv.append(script_of([i for i in ids_r if i], tok))
            R[f"T2/T3 {s}"] = {"speech_output_latin_pct": pct_latin(sp),
                               "background_only_output_latin_pct": pct_latin([(x[0], x[1]) for x in bg]),
                               "background_only_nonblank_per_frame": round(sum(x[2] for x in bg) / max(sum(x[3] for x in bg), 1), 3),
                               "reversed_speech_output_latin_pct": pct_latin(rv)}
        out["results"][name] = R
        print(name, json.dumps(R, indent=1), flush=True)
        del m; torch.cuda.empty_cache()
    (ROOT / "experiments/rootcause/lang_decision_debug.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
