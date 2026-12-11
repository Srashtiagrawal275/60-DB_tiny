"""Diagnostic (read-only): does a checkpoint's output depend on the input audio?

For a fixed set of validation clips (hi / en / hi-en, short and long) reports, per clip:
blank-frame %, unique argmax tokens, non-blank frames, greedy hypothesis, mean max-prob, and,
across clips, the cosine similarity of mean-pooled encoder outputs and of mean softmax vectors,
plus within-clip variation of the logits over time. Also checks feature statistics.

Usage: python scripts/diag_logits.py <run_dir> <packed_set> [ckpt_name]
Writes <run_dir>/diag_logits.json. Does not modify the run.
"""
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, feature_lengths  # noqa: E402
from src.decoding.ctc import greedy_ids  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402


def pick(ds):
    """2 clips per language: one short (2-4 s) and one long (>= 10 s), fixed (first match in file order)."""
    chosen = {}
    for i, it in enumerate(ds.items):
        sec = it["n"] / 16000
        kind = "short" if 2 <= sec <= 4 else "long" if sec >= 10 else None
        if kind and (it["language"], kind) not in chosen:
            chosen[(it["language"], kind)] = i
    return [chosen[k] for k in sorted(chosen)]


@torch.no_grad()
def main():
    run, setname = Path(sys.argv[1]), sys.argv[2]
    ck_name = sys.argv[3] if len(sys.argv) > 3 else "best.ckpt"
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    ds = PackedAudio(Path(dcfg["data_root"]) / "packed", setname)
    ck = torch.load(run / ck_name, map_location="cpu", weights_only=False)
    tok = Tokenizer.load(run / "tokenizer.json")
    model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
    model.load_state_dict(ck["model"])
    model.eval()
    feat = LogMel(ck["n_mels"])
    rows, pooled, mean_probs = [], [], []
    for i in pick(ds):
        it = ds.items[i]
        wav = torch.from_numpy(ds.wav(i))[None]
        f = feat(wav)
        fl = feature_lengths(torch.tensor([wav.size(1)]))
        enc, ol = model.encode(f, fl)
        logits = model.out(enc)[0]
        p = logits.softmax(-1)
        am = logits.argmax(-1)
        hyp = tok.decode(greedy_ids(logits[None], ol)[0])
        nb = am[am != tok.blank_id]
        top_nb = torch.bincount(nb, minlength=len(tok)).argmax().item() if len(nb) else None
        rows.append({
            "id": it["id"], "lang": it["language"], "sec": round(it["n"] / 16000, 2), "ref": it["text"][:80],
            "hyp": hyp[:80], "frames": int(ol), "blank_pct": round(100 * float((am == tok.blank_id).float().mean()), 1),
            "nonblank_frames": int(len(nb)), "unique_argmax_tokens": int(am.unique().numel()),
            "top_nonblank_token": None if top_nb is None else tok.decode([top_nb]),
            "mean_max_prob": round(float(p.max(-1).values.mean()), 3),
            "mean_blank_prob": round(float(p[:, tok.blank_id].mean()), 3),
            "logit_std_over_time": round(float(logits.std(0).mean()), 4),
            "feat_mean": round(float(f.mean()), 3), "feat_std": round(float(f.std()), 3),
            "feat_finite": bool(torch.isfinite(f).all()),
            "normalized_feat_std": round(float(((f - model.cmvn_mean) / model.cmvn_std).std()), 3),
            "enc_std_over_time": round(float(enc[0].std(0).mean()), 4),
        })
        pooled.append(enc[0].mean(0))
        mean_probs.append(p.mean(0))
    P = torch.stack(pooled)
    Q = torch.stack(mean_probs)
    cos = lambda M: torch.nn.functional.cosine_similarity(M[:, None], M[None], dim=-1)  # noqa: E731
    off = ~torch.eye(len(P), dtype=torch.bool)
    out = {"run": str(run), "ckpt": ck_name, "update": ck["state"]["update"], "vocab": len(tok),
           "clips": rows,
           "mean_pairwise_cos_encoder_pooled": round(float(cos(P)[off].mean()), 4),
           "mean_pairwise_cos_mean_softmax": round(float(cos(Q)[off].mean()), 4)}
    (run / "diag_logits.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
