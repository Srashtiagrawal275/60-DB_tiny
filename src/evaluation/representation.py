"""Layer-wise representation diagnostics (master prompt §7B/C, E5).

For a fixed set of clips, each processed alone (no padding), measures at the encoder input (after
subsampling + projection, "layer 0") and after every Conformer block ("layer i"):
  * act_std           overall standard deviation of the activations
  * time_var_ratio    mean over channels of the std over time, divided by act_std
                      (near 0 = every frame looks the same = the audio's time structure is gone)
  * cross_clip_cos    mean pairwise cosine similarity of the time-averaged vectors of different clips
                      (near 1 = different recordings give the same representation)
and on the CTC output: blank-frame %, mean max-probability, cross-clip cosine of the mean softmax.

Runs in eval mode under no_grad: no dropout, no random numbers, no parameter or optimizer change.
Works for models with `_subsample`, `blocks`, `output_lengths`, `out` (HybridRNNTCTC).
"""
import torch
import torch.nn.functional as F

from src.data.packed import feature_lengths


def _pairwise_cos(M):
    if M.size(0) < 2:
        return None
    c = F.cosine_similarity(M[:, None], M[None], dim=-1)
    off = ~torch.eye(M.size(0), dtype=torch.bool, device=M.device)
    return round(float(c[off].mean()), 4)


@torch.no_grad()
def layer_stats(model, featurizer, ds, idx, device, blank_id=0):
    was_training = model.training
    model.eval()
    acts = None
    probs, blank, maxp = [], [], []
    for i in idx:
        wav = torch.from_numpy(ds.wav(i))[None].to(device)
        f = featurizer(wav)
        fl = feature_lengths(torch.tensor([wav.size(1)])).to(device)
        x, _ = model._subsample(f)
        ol = model.output_lengths(fl)
        valid = torch.arange(x.size(1), device=device)[None, :] < ol[:, None]
        layer_out = [x[0].float()]
        for b in model.blocks:
            x = b(x, valid)
            layer_out.append(x[0].float())
        if acts is None:
            acts = [[] for _ in layer_out]
        for L, a in enumerate(layer_out):
            acts[L].append(a)
        p = model.out(x[0]).float().softmax(-1)
        probs.append(p.mean(0))
        blank.append(float((p.argmax(-1) == blank_id).float().mean()))
        maxp.append(float(p.max(-1).values.mean()))
    layers = []
    for L, al in enumerate(acts):
        std = [float(a.std()) for a in al]
        tvr = [float(a.std(0).mean() / a.std().clamp_min(1e-12)) for a in al]
        layers.append({"layer": L, "act_std": round(sum(std) / len(std), 4),
                       "time_var_ratio": round(sum(tvr) / len(tvr), 4),
                       "cross_clip_cos": _pairwise_cos(torch.stack([a.mean(0) for a in al]))})
    if was_training:
        model.train()
    return {"clips": len(idx), "layers": layers,
            "ctc": {"blank_pct": round(100 * sum(blank) / len(blank), 2),
                    "mean_max_prob": round(sum(maxp) / len(maxp), 4),
                    "cross_clip_cos_mean_softmax": _pairwise_cos(torch.stack(probs))}}
