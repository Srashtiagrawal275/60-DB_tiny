"""Root-cause audit, step 2 (read-only, 2026-12-08): layer-wise acoustic-information diagnostics.

Same 24 fixed v1_val_clean clips (8 per language, 3-8 s) for every checkpoint and every stage:
  feats (log-Mel after CMVN) -> conv1 -> conv2 -> encoder input (after sub_norm, ReLU, Linear) -> block 1..12 -> CTC logits
Per stage:
  std, max|x|                         activation scale
  tv          within-clip variance / total variance (time variation; ~0 = every frame of a clip looks the same)
  interclip   mean pairwise cosine of centred clip means (1 = all clips look the same)
  eff_rank    participation ratio of the frame covariance eigenvalues (how many directions are used)
  retrieval   acoustic-detail test: add white noise (20 dB SNR) to the audio; for speech frames of the noisy
              version, find the nearest frame (cosine) among ALL frames of all clean clips. Correct = same clip and
              |dt| <= 1 frame at that stage's rate. High = the stage keeps frame-specific acoustic detail.
  rel_change  ||out(noisy) - out(clean)|| / ||out(clean)||  (sensitivity to the input)
Usage: python scripts/rc_layerwise.py  -> experiments/rootcause/layerwise.json
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402

OUT = ROOT / "experiments/rootcause"
CKPTS = [("E5_u0_random_init", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u000000.ckpt"),
         ("E5_u1000", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u001000.ckpt"),
         ("E5_u2000", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u002000.ckpt"),
         ("E5_u3000", "experiments/diag/e5_bucket_shuffle_pool293/ckpt_u003000.ckpt"),
         ("E6_u5000", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u005000.ckpt"),
         ("E6_u7000", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u007000.ckpt"),
         ("E6_u11000_collapsed", "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u011000.ckpt"),
         ("E1_overfit40_u4000", "experiments/diag/e1_overfit40b_codepoint/ckpt_u004000.ckpt")]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def pick_clips(ds):
    out = []
    for lang in ("en", "hi", "hi-en"):
        c = [i for i, it in enumerate(ds.items) if it["language"] == lang and 3 <= it["n"] / 16000 <= 8]
        out += c[:: max(1, len(c) // 8)][:8]
    return out


@torch.no_grad()
def stages(model, f):
    """f (1,T,80) raw log-Mel -> list of (name, (T_s, D) tensor, stride)."""
    res = []
    x = ((f - model.cmvn_mean) / model.cmvn_std)
    res.append(("feats_cmvn", x[0], 1))
    x = x.transpose(1, 2)
    for i, conv in enumerate(model.subs):
        x, _ = conv(torch.relu(x) if i else x, None)
        res.append((f"conv{i + 1}", x[0].T, 2 ** (i + 1)))
    x = torch.relu(model.sub_norm(x)).transpose(1, 2)
    x = model.inp(x)
    res.append(("enc_input", x[0], 4))
    T = x.size(1)
    valid = torch.ones(1, T, dtype=torch.bool, device=x.device)
    for k, b in enumerate(model.blocks):
        x = b(x, valid)
        res.append((f"block{k + 1:02d}", x[0], 4))
    res.append(("ctc_logits", model.out(x)[0], 4))
    return res


def metrics(clean, noisy, speech_masks):
    """clean/noisy: list over clips of (T,D). speech_masks: list of bool (T,) at this stage's rate."""
    allc = torch.cat(clean)
    mu = allc.mean(0)
    tot_var = (allc - mu).pow(2).sum(1).mean()
    within = torch.cat([(c - c.mean(0)).pow(2).sum(1) for c in clean]).mean()
    means = torch.stack([c.mean(0) - mu for c in clean])
    mn = F.normalize(means, dim=1)
    cs = mn @ mn.T
    n = cs.size(0)
    inter = float((cs.sum() - n) / (n * (n - 1)))
    cov = torch.cov((allc - mu).T.double())
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    pr = float(ev.sum() ** 2 / ev.pow(2).sum())
    # retrieval
    keys = F.normalize(allc - mu, dim=1)
    kid = torch.cat([torch.full((c.size(0),), k) for k, c in enumerate(clean)]).to(allc.device)
    kt = torch.cat([torch.arange(c.size(0)) for c in clean]).to(allc.device)
    hit, tot = 0, 0
    for k, (nz, m) in enumerate(zip(noisy, speech_masks)):
        q = F.normalize(nz[m] - mu, dim=1)
        qt = torch.arange(nz.size(0), device=allc.device)[m]
        nn_ = (q @ keys.T).argmax(1)
        hit += int(((kid[nn_] == k) & ((kt[nn_] - qt).abs() <= 1)).sum())
        tot += q.size(0)
    rel = float(torch.cat([(a - b).flatten() for a, b in zip(noisy, clean)]).norm() /
                torch.cat([b.flatten() for b in clean]).norm())
    return {"std": round(float(allc.std()), 4), "max_abs": round(float(allc.abs().max()), 2),
            "tv": round(float(within / tot_var), 4), "interclip_cos": round(inter, 4), "eff_rank": round(pr, 2),
            "retrieval_pct": round(100 * hit / max(tot, 1), 1), "rel_change_20dB_noise": round(rel, 4)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    ds = PackedAudio(Path(dcfg["data_root"]) / "packed", "v1_val_clean")
    idx = pick_clips(ds)
    feat = LogMel(80).to(DEV)
    g = torch.Generator().manual_seed(123)
    wavs, nwavs = [], []
    for i in idx:
        w = torch.from_numpy(ds.wav(i))
        noise = torch.randn(w.shape, generator=g)
        noise *= w.pow(2).mean().sqrt() / noise.pow(2).mean().sqrt() / 10.0   # 20 dB SNR
        wavs.append(w[None].to(DEV))
        nwavs.append((w + noise)[None].to(DEV))
    feats = [feat(w) for w in wavs]
    nfeats = [feat(w) for w in nwavs]
    # speech frames: log-Mel mean energy above the clip's 40th percentile
    speech = [(f[0].mean(1) > f[0].mean(1).quantile(0.4)) for f in feats]
    result = {"clips": [ds.items[i]["id"] for i in idx], "device": DEV, "checkpoints": {}}
    for name, path in CKPTS:
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        model = HybridRNNTCTC(ck["n_mels"], ck["model"]["out.weight"].size(0), **ck["preset"])
        model.load_state_dict(ck["model"])
        model.eval().to(DEV)
        per = None
        for f, nf in zip(feats, nfeats):
            s, ns = stages(model, f), stages(model, nf)
            if per is None:
                per = {n: {"stride": st, "clean": [], "noisy": []} for n, _, st in s}
            for (n, a, _), (_, b, _) in zip(s, ns):
                per[n]["clean"].append(a.float())
                per[n]["noisy"].append(b.float())
        out = {}
        for n, d in per.items():
            st = d["stride"]
            masks = []
            for m, c in zip(speech, d["clean"]):
                mm = m[::st][: c.size(0)] if st > 1 else m
                if mm.numel() < c.size(0):
                    mm = torch.cat([mm, torch.zeros(c.size(0) - mm.numel(), dtype=torch.bool, device=mm.device)])
                masks.append(mm)
            out[n] = metrics(d["clean"], d["noisy"], masks)
        result["checkpoints"][name] = out
        print(name, {k: (v["retrieval_pct"], v["tv"], v["interclip_cos"], v["eff_rank"]) for k, v in out.items()},
              flush=True)
        del model
        torch.cuda.empty_cache()
    (OUT / "layerwise.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
