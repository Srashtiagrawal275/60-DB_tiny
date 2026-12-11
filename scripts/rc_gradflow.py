"""Root-cause audit, step 3 (read-only, 2026-12-08): gradient-flow diagnostics on ONE reproducible batch.

No optimizer step is taken; checkpoints are only read. For each checkpoint:
  * fp32 forward/backward (train mode, dropout seeded, no augmentation) on the same batch
  * per-module gradient norm, weight norm, grad/weight ratio; zero / non-finite gradients
  * Adam update-to-weight ratio of the NEXT update, from the checkpoint's saved optimizer state + this gradient
    (lr * m_hat / (sqrt(v_hat) + eps), the update AdamW would apply, ignoring clipping and weight decay)
  * input sensitivity: norm of d loss / d (CMVN-normalized features)
  * AMP pass (autocast + loss scaled by the checkpoint's GradScaler scale): would this step be skipped?
Also summarizes the logged gradient records of E5 + E6 (diag_log.jsonl, kind "grad") per 1,000 updates.
Usage: python scripts/rc_gradflow.py -> experiments/rootcause/gradflow.json
"""
import json
import math
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, bucket_batches, collate, feature_lengths  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

OUT = ROOT / "experiments/rootcause"
CKPTS = [("E5_u0_random_init", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u000000.ckpt"),
         ("E5_u1000", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u001000.ckpt"),
         ("E5_u3000", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u003000.ckpt"),
         ("E6_u5000", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u005000.ckpt"),
         ("E6_u7000", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u007000.ckpt"),
         ("E6_u9000", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u009000.ckpt"),
         ("E6_u11000_collapsed", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u011000.ckpt")]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def module_of(n):
    if n.startswith("subs."):
        return f"conv{int(n.split('.')[1]) + 1}"
    if n.startswith(("sub_norm.", "inp.")):
        return n.split(".")[0]
    if n.startswith("blocks."):
        return f"block{int(n.split('.')[1]) + 1:02d}"
    if n.startswith("out."):
        return "ctc_head"
    return None  # RNN-T head (unused, rnnt_weight 0) and buffers


def norms(d):
    return {k: math.sqrt(v) for k, v in d.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    pool = PackedAudio(Path(dcfg["data_root"]) / "packed", "v1_clean_pool", max_seconds=20, min_seconds=0.5)
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    batches = bucket_batches(pool, 144, 2048, seed=1234)
    # reproducible batch: first batch (in E5's epoch-0 order) with mean clip length 4-8 s and >= 2 languages
    bidx = next(b for b in batches if 4 <= sum(pool.seconds(i) for i in b) / len(b) <= 8
                and len({pool.items[i]["language"] for i in b}) >= 2)
    wav, wl, tg, tl, items = collate(pool, bidx, tok)
    feat = LogMel(80).to(DEV)
    wav = wav.to(DEV)
    res = {"batch": {"clips": len(bidx), "seconds": round(sum(pool.seconds(i) for i in bidx), 1),
                     "languages": sorted({it["language"] for it in items}), "ids": [it["id"] for it in items]},
           "checkpoints": {}}
    for name, path in CKPTS:
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
        model.load_state_dict(ck["model"])
        model.to(DEV).train()
        # fp32 pass with input gradient
        torch.manual_seed(0)
        f = feat(wav)
        fl = feature_lengths(wl).to(DEV)
        xin = ((f - model.cmvn_mean) / model.cmvn_std).detach().requires_grad_(True)
        f_for_model = xin * model.cmvn_std + model.cmvn_mean       # identity; lets us read d loss / d normalized feats
        loss = model.loss(f_for_model, fl, tg.to(DEV), tl.to(DEV), rnnt_weight=0.0, ctc_weight=1.0)["total"]
        loss.backward()
        g2, w2, nz, nf = {}, {}, [], []
        named = dict(model.named_parameters())
        for n, p in named.items():
            m = module_of(n)
            if m is None:
                continue
            w2[m] = w2.get(m, 0.0) + float(p.detach().pow(2).sum())
            if p.grad is None or float(p.grad.abs().max()) == 0.0:
                nz.append(n)
                continue
            if not torch.isfinite(p.grad).all():
                nf.append(n)
                continue
            g2[m] = g2.get(m, 0.0) + float(p.grad.pow(2).sum())
        gn, wn = norms(g2), norms(w2)
        total_gn = math.sqrt(sum(g2.values()))
        # Adam next-update size from saved optimizer state
        upd = None
        if "opt" in ck and ck["opt"]["state"]:
            os_ = ck["opt"]
            pg = os_["param_groups"][0]
            lr, (b1, b2), eps = pg["lr"], pg["betas"], pg["eps"]
            order = list(named.keys())
            u2 = {}
            for pid, st in os_["state"].items():
                n = order[pid]
                m = module_of(n)
                p = named[n]
                if m is None or p.grad is None or "exp_avg" not in st:
                    continue
                step = float(st["step"]) + 1
                ea = b1 * st["exp_avg"].to(DEV) + (1 - b1) * p.grad
                es = b2 * st["exp_avg_sq"].to(DEV) + (1 - b2) * p.grad.pow(2)
                u = lr * (ea / (1 - b1 ** step)) / ((es / (1 - b2 ** step)).sqrt() + eps)
                u2[m] = u2.get(m, 0.0) + float(u.pow(2).sum())
            upd = {m: round(math.sqrt(v) / max(wn[m], 1e-12), 7) for m, v in u2.items()}
        # AMP pass: would the step be skipped?
        model.zero_grad(set_to_none=True)
        torch.manual_seed(0)
        scale = float(ck.get("scaler", {}).get("scale", 65536.0)) if ck.get("scaler") else 65536.0
        with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
            l2 = model.loss(feat(wav), fl, tg.to(DEV), tl.to(DEV), rnnt_weight=0.0, ctc_weight=1.0)["total"]
        (l2 * scale).backward()
        amp_inf = [n for n, p in named.items() if p.grad is not None and not torch.isfinite(p.grad).all()]
        res["checkpoints"][name] = {
            "update": ck.get("state", {}).get("update"), "loss_fp32": round(float(loss), 4),
            "grad_norm_total": round(total_gn, 4), "would_clip_at_5": total_gn > 5.0,
            "input_grad_norm": round(float(xin.grad.norm()), 6),
            "input_grad_per_frame_rms": round(float(xin.grad.pow(2).sum(-1).sqrt().mean()), 7),
            "zero_or_no_grad_params": nz, "nonfinite_grad_params": nf,
            "grad_norm": {k: round(v, 5) for k, v in gn.items()},
            "weight_norm": {k: round(v, 3) for k, v in wn.items()},
            "grad_to_weight": {k: round(gn.get(k, 0.0) / max(wn[k], 1e-12), 7) for k in wn},
            "adam_update_to_weight": upd,
            "amp": {"scale": scale, "nonfinite_grad_params": len(amp_inf), "step_would_be_skipped": bool(amp_inf),
                    "first_nonfinite": amp_inf[:5]}}
        r = res["checkpoints"][name]
        print(name, "loss", r["loss_fp32"], "gn", r["grad_norm_total"], "in_grad", r["input_grad_norm"],
              "amp_skip", r["amp"]["step_would_be_skipped"], "| gn conv1/conv2/inp/b01/b06/b12/ctc:",
              [round(gn.get(k, 0), 3) for k in ("conv1", "conv2", "inp", "block01", "block06", "block12", "ctc_head")],
              "| adam upd/w:", None if upd is None else
              [upd.get(k) for k in ("conv1", "conv2", "inp", "block01", "block06", "block12", "ctc_head")], flush=True)
        del model
        torch.cuda.empty_cache()
    # logged history (E5 + E6)
    hist = {}
    for run in ("e5_bucket_shuffle_pool293", "e6_resume_e5_3pass_pool293"):
        for line in open(ROOT / f"experiments/diag/{run}/diag_log.jsonl", encoding="utf-8"):
            d = json.loads(line)
            if d.get("kind") != "grad":
                continue
            k = (d["update"] - 1) // 1000
            h = hist.setdefault(k, {"records": 0, "clipped": 0, "skipped": 0, "max_preclip": 0.0, "sub_gn": [],
                                    "sub_rel": [], "ctc_rel": [], "blk_rel": [], "scale_min": 1e12})
            h["records"] += 1
            h["clipped"] += d["clipped"]
            h["skipped"] += d.get("step_skipped", False)
            h["max_preclip"] = max(h["max_preclip"], d["grad_norm_total_preclip"])
            h["sub_gn"].append(d["grad_norm"].get("subsampling", 0.0))
            h["sub_rel"].append(d["rel_update"].get("subsampling", 0.0))
            h["ctc_rel"].append(d["rel_update"].get("ctc_head", 0.0))
            h["blk_rel"].append(d["rel_update"].get("block_06", 0.0))
            h["scale_min"] = min(h["scale_min"], d.get("amp_scale") or 1e12)
    med = lambda v: sorted(v)[len(v) // 2] if v else None  # noqa: E731
    res["logged_history_per_1k_updates"] = {
        f"{k * 1000}-{k * 1000 + 999}": {"records": h["records"], "clipped": h["clipped"], "amp_skipped": h["skipped"],
                                         "max_preclip_norm": round(h["max_preclip"], 2),
                                         "median_subsampling_grad": round(med(h["sub_gn"]), 4),
                                         "max_subsampling_grad": round(max(h["sub_gn"]), 3),
                                         "median_rel_update_subsampling": med(h["sub_rel"]),
                                         "median_rel_update_block06": med(h["blk_rel"]),
                                         "median_rel_update_ctc_head": med(h["ctc_rel"]),
                                         "min_amp_scale": h["scale_min"]}
        for k, h in sorted(hist.items())}
    for k, v in res["logged_history_per_1k_updates"].items():
        print(k, v, flush=True)
    (OUT / "gradflow.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
