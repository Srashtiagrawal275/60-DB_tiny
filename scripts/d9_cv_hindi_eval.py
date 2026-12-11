"""D9 read-only evaluation: D6 u3000, D4 u3000, D6 u2000 on the Common Voice HINDI probe (v1_cv27_hi_probe).
Uses score() from scripts/rc_d6_svarah_eval.py (same metrics). Applies the pre-registered reading in
experiments/rootcause/d9_provenance/D9_PREREGISTRATION.md. No training; probe files sha256-verified unchanged.
Output: experiments/rootcause/d9_cv_hindi_probe.json (+ _hyps.jsonl)
"""
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rc_d6_svarah_eval as E  # noqa: E402

CKPTS = [("D6", 3000), ("D4", 3000), ("D6", 2000)]


def main():
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    out = ROOT / "experiments/rootcause/d9_cv_hindi_probe.json"
    assert not out.exists(), f"{out} exists"
    files = E.set_files(packed, "v1_cv27_hi_probe")
    before = {f.name: E.sha(f) for f in files}
    tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    feat = E.LogMel(80).to(E.DEV)
    ds = E.PackedAudio(packed, "v1_cv27_hi_probe")
    idx = list(range(len(ds)))
    res = {"clips": len(idx), "sha256": before, "results": {}}
    with open(out.with_name(out.stem + "_hyps.jsonl"), "w", encoding="utf-8") as h:
        for run, u in CKPTS:
            ck = torch.load(ROOT / E.RUNS[run] / f"ckpt_u{u:06d}.ckpt", map_location="cpu", weights_only=False)
            m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
            r = E.score(m, feat, tok, ds, idx, latin, deva, h, f"{run}_u{u}")
            r["devanagari_share_speech_frames_pct"] = round(100 - r["latin_share_speech_frames_pct"], 1)
            res["results"][f"{run}_u{u}"] = r
            print(run, u, r, flush=True)
            del m; torch.cuda.empty_cache()
    assert {f.name: E.sha(f) for f in files} == before, "probe files changed!"
    d6, d4 = res["results"]["D6_u3000"], res["results"]["D4_u3000"]
    lat6 = d6["hyps_mostly_latin_pct"]
    res["VERDICT"] = ("SHORTCUT CONFIRMED" if lat6 >= 50 and lat6 >= d4["hyps_mostly_latin_pct"] + 30 else
                      "SHORTCUT REFUTED" if lat6 <= 10 and d6["devanagari_share_speech_frames_pct"] >= 90 else "MIXED")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("VERDICT", res["VERDICT"])


if __name__ == "__main__":
    main()
