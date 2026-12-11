"""D8a evaluation - READ-ONLY (run only after D8a is trained with owner approval). Pre-registered: docs/D8_PROPOSAL.md.

Same metric code as scripts/rc_d6_svarah_eval.py (score, hindi_gate); same read-only guarantees (memmap "r", sha256
before/after, no_grad, refuses checkpoints trained on Svarah, refuses to overwrite).
Runs: D8a, D6, D4 at the same fixed updates (default 1000,2000,3000; decision at the last).
Sets: v1_test_svarah (en), v1_cv27_hi_test (CV Hindi, speakers disjoint from D8a training), v1_cv27_india_dev
      (CV English, speakers disjoint from training), v1_val_clean (en / hi / hi-en).
Decision at the last update (D8a):
  1  Svarah hypotheses mostly Latin >= 80 %   1b Svarah speech-frame Latin share >= 80 %
  2  CV-Hindi test hypotheses mostly Latin <= 10 %
  3  CV-English dev hypotheses mostly Latin >= 80 %
  4  Hindi gate (v1_val_clean hi, vs D4) = hindi_gate(...)["PASS"]; also reported vs D6
  D8a SUCCESS = 1 and 1b and 2 and 3 and 4;  SHORTCUT_BROKEN_WITHIN_CV = 2 and 3
Output: experiments/rootcause/d8a_eval_u<update>.json (+ _hyps.jsonl), experiments/rootcause/d8a_eval_summary.json
Usage: .venv310gpu/Scripts/python scripts/rc_d8a_eval.py [--updates 1000,2000,3000] [--limit N (smoke only)]
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rc_d6_svarah_eval as E  # noqa: E402

RUNS = {"D8a": "experiments/rootcause/d8a_cvhi", **E.RUNS}
SETS = {"svarah": "v1_test_svarah", "cv_hi_test": "v1_cv27_hi_test", "cv_en_dev": "v1_cv27_india_dev",
        "val_clean": "v1_val_clean"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", default="1000,2000,3000")
    ap.add_argument("--runs", default="D8a,D6,D4")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    feat = E.LogMel(80).to(E.DEV)
    for s, n in SETS.items():
        assert (packed / f"{n}.jsonl").exists(), f"missing set {n}"
    files = sorted({f for n in SETS.values() for f in E.set_files(packed, n)})
    before = {f.name: E.sha(f) for f in files}
    ups = [int(u) for u in a.updates.split(",")]
    tag = f"_LIMIT{a.limit}_SMOKE" if a.limit else ""
    allres = {}
    for u in ups:
        out = ROOT / f"experiments/rootcause/d8a_eval_u{u}{tag}.json"
        assert not out.exists(), f"{out} exists"
        R = {}
        with open(out.with_name(out.stem + "_hyps.jsonl"), "w", encoding="utf-8") as h:
            for r in a.runs.split(","):
                p = ROOT / RUNS[r] / f"ckpt_u{u:06d}.ckpt"
                assert p.exists(), f"missing {p}"
                ck = torch.load(p, map_location="cpu", weights_only=False)
                assert "svarah" not in str(ck.get("config", {}).get("train", "")).lower()
                m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
                R[r] = {}
                for s, n in SETS.items():
                    ds = E.PackedAudio(packed, n)
                    for lg in sorted({it["language"] for it in ds.items}):
                        idx = [i for i, it in enumerate(ds.items) if it["language"] == lg][: a.limit or None]
                        R[r][f"{s}|{lg}"] = E.score(m, feat, tok, ds, idx, latin, deva, h, f"{r}|u{u}|{s}|{lg}")
                        print(f"u{u}", r, s, lg, R[r][f"{s}|{lg}"], flush=True)
                del m; torch.cuda.empty_cache()
        out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        allres[u] = R
    assert {f.name: E.sha(f) for f in files} == before, "evaluation files changed!"
    D, d = allres[ups[-1]], allres[ups[-1]].get("D8a")
    summ = {"updates": ups, "decision_update": ups[-1], "smoke_test_not_a_result": bool(a.limit),
            "sha256_files": before, "sha256_after_verified_identical": True}
    if d:
        c = {"1_svarah_mostly_latin_ge_80": d["svarah|en"]["hyps_mostly_latin_pct"] >= 80,
             "1b_svarah_speech_latin_ge_80": d["svarah|en"]["latin_share_speech_frames_pct"] >= 80,
             "2_cv_hindi_test_mostly_latin_le_10": d["cv_hi_test|hi"]["hyps_mostly_latin_pct"] <= 10,
             "3_cv_english_dev_mostly_latin_ge_80": d["cv_en_dev|en"]["hyps_mostly_latin_pct"] >= 80}
        if "D4" in D:
            g = E.hindi_gate(d["val_clean|hi"], D["D4"]["val_clean|hi"]); c["4_hindi_gate_vs_D4"] = g["PASS"]
            summ["hindi_gate_vs_D4"] = g
        if "D6" in D:
            summ["hindi_vs_D6 (reported)"] = E.hindi_gate(d["val_clean|hi"], D["D6"]["val_clean|hi"])
        summ["criteria"] = c
        summ["SHORTCUT_BROKEN_WITHIN_CV"] = c["2_cv_hindi_test_mostly_latin_le_10"] and c["3_cv_english_dev_mostly_latin_ge_80"]
        summ["D8a_SUCCESS"] = all(c.values())
        summ["key_metrics"] = {f"{r}|{k}": {m: D[r][k][m] for m in ("hyps_mostly_latin_pct", "reversal_penalty", "cer",
                               "char_accuracy_pct", "own_beats_other_pct")} for r in D for k in D[r]}
    out = ROOT / f"experiments/rootcause/d8a_eval_summary{tag}.json"
    assert not out.exists()
    out.write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "key_metrics"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
