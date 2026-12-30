"""Held-out evaluation of a fit-test final checkpoint (INFORMATION ONLY; pre-registered in
docs/ARCHITECTURE_COMPARISON_PLAN.md §2). Read-only on checkpoints and lists.

    python scripts/arch_fit_heldout_eval.py <run_dir> <ckpt_name> <out_json>

Works for train.py runs (hybrid / dscnn_gru) and train_arch.py runs (zipformer2). Primary decoder:
greedy RNN-T for zipformer2 (CTC also), greedy CTC otherwise. Sets: v3_eval_vaani, v3_eval_nisp.
"""
import json
import sys
import warnings
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio  # noqa: E402
from src.evaluation.evaluate import evaluate  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SETS = ["v3_eval_vaani", "v3_eval_nisp"]


def main(run_dir, ckpt_name, out_json):
    run = ROOT / run_dir
    out = ROOT / out_json
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    ck = torch.load(run / ckpt_name, map_location="cpu")
    tok = Tokenizer.load(run / "tokenizer.json")
    if "meta" in ck:  # train_arch.py
        from src.models.zipformer2.asr_model import Zipformer2Transducer
        m = Zipformer2Transducer(80, ck["meta"]["vocab"], **ck["meta"]["preset"])
        decoders = ["rnnt", "ctc"]
    else:
        from src.models.dscnn_gru import DSCNNGRUCTC
        from src.models.hybrid_rnnt_ctc import HybridRNNTCTC
        cls = {"hybrid": HybridRNNTCTC, "dscnn_gru": DSCNNGRUCTC}[ck["model_family"]]
        m = cls(ck["n_mels"], len(tok), **ck["preset"])
        decoders = ["ctc"]
    m.load_state_dict(ck["model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(dev).eval()
    feat = LogMel(80).to(dev)
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml"))["data_root"]) / "packed"
    res = {"run": run_dir, "ckpt": ckpt_name, "update": ck["state"]["update"], "note": "information only", "sets": {}}
    for s in SETS:
        ds = PackedAudio(packed, s)
        res["sets"][s] = {}
        for d in decoders:
            with torch.no_grad():
                r = evaluate(m, feat, ds, tok, dev, keep_hyps=True, decoder=d, max_batch_seconds=120.0)
            res["sets"][s][d] = {"per_language": r["per_language"], "macro": r["macro"], "micro": r["micro"],
                                 "examples": r["hyps"][:5]}
            hp = out.with_name(out.stem + f"_{s}_{d}_hyps.jsonl")
            with open(hp, "w", encoding="utf-8") as f:
                for h in r["hyps_detail"]:
                    f.write(json.dumps(h, ensure_ascii=False) + "\n")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({s: {d: v["per_language"] for d, v in x.items()} for s, x in res["sets"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
