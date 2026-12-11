"""Side-by-side comparison of training runs on the SAME validation set (never the frozen test set).

Reads each run's run_meta.json and train_log.jsonl and reports the best-validation checkpoint's
per-language CER/WER together with model size.

Usage: python scripts/phase4_compare.py experiments/phase4/run1_small experiments/phase4/run2_conformer_c_s
"""
import json
import sys
from pathlib import Path


def summarize(run_dir: Path):
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    evals = [json.loads(l) for l in open(run_dir / "train_log.jsonl", encoding="utf-8") if '"eval_update"' in l]
    if not evals:
        return None
    best = min(evals, key=lambda e: e["macro"]["cer"])
    return {"run": run_dir.name, "family": meta.get("model_family", "dscnn_gru"), "preset": meta["config"]["preset"],
            "params_M": meta["params"] / 1e6, "size_mb": meta["size_mb_fp32"], "device": meta["device"],
            "best_update": best["eval_update"], "last_update": evals[-1]["eval_update"],
            "per_language": best["per_language"], "macro": best["macro"], "micro": best["micro"]}


def main(dirs):
    rows = [r for r in (summarize(Path(d)) for d in dirs) if r]
    langs = sorted({l for r in rows for l in r["per_language"]})
    head = ["run", "params", "MB fp32", "best@upd"] + [f"{l} CER/WER" for l in langs] + ["macro CER/WER"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        cells = [f"{r['run']} ({r['family']} {r['preset']})", f"{r['params_M']:.2f} M", f"{r['size_mb']:.1f}",
                 f"{r['best_update']}/{r['last_update']}"]
        cells += [f"{r['per_language'][l]['cer']:.1%} / {r['per_language'][l]['wer']:.1%}" for l in langs]
        cells.append(f"{r['macro']['cer']:.1%} / {r['macro']['wer']:.1%}")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
