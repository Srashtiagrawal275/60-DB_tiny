"""Score archfit_20261214_r1 with the pre-registered rules (docs/ARCHITECTURE_COMPARISON_PLAN.md §2). Read-only.

Final checkpoint (update 3,000) hypotheses on the 664 fit clips, primary decoder (A/B greedy CTC, C greedy RNN-T).
PASS: every language CER <= 0.20 and WER <= 0.40, plus >= 90 % distinct outputs and < 2 % empty outputs.
PARTIAL: macro CER <= 0.40. FAIL otherwise. Writes <exp>/fit_scores.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import cer, wer  # noqa: E402

EXP = ROOT / "experiments/arch_redesign/archfit_20261214_r1"
ARMS = {"C2_zf2_bpe1024": [("rnnt", "hyps/u003000_arch_fit_v1_rnnt.jsonl"), ("ctc", "hyps/u003000_arch_fit_v1_ctc.jsonl")],
        "C1_zf2_cp": [("rnnt", "hyps/u003000_arch_fit_v1_rnnt.jsonl"), ("ctc", "hyps/u003000_arch_fit_v1_ctc.jsonl")],
        "A_conformer": [("ctc", "eval_hyps/u003000_val.json")],
        "B_gru": [("ctc", "eval_hyps/u003000_val.json")]}


def load(p):
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in open(p, encoding="utf-8")]
    return json.load(open(p, encoding="utf-8"))


def score(rows):
    per = {}
    for L in ("en", "hi", "hi-en"):
        s = [r for r in rows if r["lang"] == L]
        per[L] = {"clips": len(s), "cer": round(cer([r["ref"] for r in s], [r["hyp"] for r in s]), 4),
                  "wer": round(wer([r["ref"] for r in s], [r["hyp"] for r in s]), 4)}
    macro = round(sum(v["cer"] for v in per.values()) / 3, 4)
    distinct = len({r["hyp"] for r in rows}) / len(rows)
    empty = sum(1 for r in rows if not r["hyp"].strip()) / len(rows)
    exact = sum(1 for r in rows if r["hyp"] == r["ref"])
    ok = all(v["cer"] <= 0.20 and v["wer"] <= 0.40 for v in per.values()) and distinct >= 0.90 and empty < 0.02
    verdict = "PASS" if ok else "PARTIAL" if macro <= 0.40 else "FAIL"
    return {"per_language": per, "macro_cer": macro, "distinct_share": round(distinct, 4), "empty_share": round(empty, 4),
            "exact_match_clips": exact, "clips": len(rows), "verdict": verdict}


def main():
    out = {}
    for arm, decs in ARMS.items():
        out[arm] = {}
        for i, (d, rel) in enumerate(decs):
            rows = load(EXP / arm / rel)
            assert len(rows) == 664, (arm, len(rows))
            r = score(rows)
            r["role"] = "PRIMARY (pre-registered)" if i == 0 else "secondary (information)"
            out[arm][d] = r
    (EXP / "fit_scores.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for arm, v in out.items():
        for d, r in v.items():
            print(f"{arm:16s} {d:4s} {r['role'][:9]:9s} {r['verdict']:7s} macroCER {r['macro_cer']:.3f} "
                  + " ".join(f"{L} {x['cer']:.3f}/{x['wer']:.3f}" for L, x in r["per_language"].items())
                  + f" distinct {r['distinct_share']:.3f} empty {r['empty_share']:.3f} exact {r['exact_match_clips']}")


if __name__ == "__main__":
    main()
