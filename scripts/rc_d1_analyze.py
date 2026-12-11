"""D1 analysis (read-only, 2026-12-08). The ONLY code that reads the held-out test set rc_d1_synth_test.

Runs AFTER training, on the saved checkpoints of experiments/rootcause/d1_synthetic (u0, 500, 1000, 1500, 2000):
  * test CER (300 held-out sequences, seed 2) and train CER (fixed 300-sequence sample of the training set)
  * per-symbol accuracy + confusion matrix (Levenshtein alignment), predicted-symbol distribution, blank-frame %
  * representation (24 fixed test clips): eff. rank / time variation / frame retrieval for conv1, conv2, enc_input,
    block01, block06, block12, ctc_logits (same metric code as scripts/rc_layerwise.py)
  * gradient flow on one fixed TRAINING batch (fp32, no optimizer step) + Adam update/weight from the checkpoint
  * logged history (diag_log.jsonl): clipping, non-finite gradients, AMP skips
  * shortcut probes on 100 NEW sequences (seed 4) synthesised 3 ways with the same texts:
      control  - normal alphabet
      swap     - every letter c is played with the frequencies of letter pi(c) (fixed derangement). A model that reads
                 frequency outputs pi(text); a model using duration / silence / amplitude cannot follow the swap.
      uniform  - every tone 110 ms, every gap 40 ms, no gain change: removes duration / gap / level cues.
Nothing it computes is written back into the run or used for checkpoint selection.
Usage: python scripts/rc_d1_analyze.py -> experiments/rootcause/d1_analysis.json
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import rc_d1_make_synth as G  # noqa: E402
import rc_layerwise as LW  # noqa: E402
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402
from src.decoding.ctc import greedy_ids  # noqa: E402
from src.evaluation.metrics import cer  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

RUN = ROOT / "experiments/rootcause/d1_synthetic"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
STAGES = ["conv1", "conv2", "enc_input", "block01", "block06", "block12", "ctc_logits"]


def align(r, h):
    """Levenshtein alignment -> list of (ref_char or None, hyp_char or None)."""
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, out = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            out.append((r[i - 1], h[j - 1])); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            out.append((r[i - 1], None)); i -= 1
        else:
            out.append((None, h[j - 1])); j -= 1
    return out[::-1]


@torch.no_grad()
def decode_wavs(model, feat, wavs):
    hyps, blank, frames = [], 0, 0
    for w in wavs:
        f = feat(torch.as_tensor(w, dtype=torch.float32)[None].to(DEV))
        lg, ol = model(f, torch.tensor([f.size(1)], device=DEV))
        am = lg[0].argmax(-1)
        blank += int((am == 0).sum()); frames += am.numel()
        hyps.append(greedy_ids(lg, ol)[0])
    return hyps, 100 * blank / max(frames, 1)


def synth(texts, seed, freq=None, uniform=False):
    """Same synthesis as rc_d1_make_synth.sequence, for GIVEN texts; optional alphabet override / uniform timing."""
    rng = np.random.default_rng(seed)
    out = []
    for text in texts:
        parts = [np.zeros(int((0.1 if uniform else rng.uniform(0.05, 0.2)) * G.SR))]
        for k, c in enumerate(text):
            dur = 0.11 if uniform else rng.uniform(0.06, 0.16)
            n = int(dur * G.SR)
            t = np.arange(n) / G.SR
            f1, f2 = ((f * rng.uniform(0.97, 1.03)) for f in (freq or G.FREQ)[c])
            x = np.sin(2 * np.pi * f1 * t + rng.uniform(0, 6.28)) + np.sin(2 * np.pi * f2 * t + rng.uniform(0, 6.28))
            r = int(0.01 * G.SR)
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
            x[:r] *= ramp; x[-r:] *= ramp[::-1]
            parts.append(x / np.sqrt(np.mean(x ** 2)) * 0.1)
            if k + 1 < len(text):
                g = 0.04 if uniform else (rng.uniform(0.04, 0.08) if text[k + 1] == c else rng.uniform(0.0, 0.08))
                parts.append(np.zeros(int(g * G.SR)))
        parts.append(np.zeros(int((0.1 if uniform else rng.uniform(0.05, 0.2)) * G.SR)))
        x = np.concatenate(parts)
        x = x + rng.standard_normal(len(x)) * 0.1 / 10 ** (25 / 20)
        if not uniform:
            x *= 10 ** (rng.uniform(-6, 6) / 20)
        out.append(np.clip(x, -1, 1).astype(np.float32))
    return out


def main():
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    packed = Path(dcfg["data_root"]) / "packed"
    test = PackedAudio(packed, "rc_d1_synth_test")
    train = PackedAudio(packed, "rc_d1_synth_train")
    tok = Tokenizer.load(RUN / "tokenizer.json")
    feat = LogMel(80).to(DEV)
    tr_idx = sorted(random.Random(99).sample(range(len(train)), 300))
    letters = G.LETTERS
    # probes: 100 new texts (seed 4), fixed derangement pi (seed 5)
    prng = np.random.default_rng(4)
    ptexts = ["".join(prng.choice(list(letters)) for _ in range(int(prng.integers(4, 26)))) for _ in range(100)]
    perm = list(letters)
    rr = random.Random(5)
    while any(a == b for a, b in zip(perm, letters)):
        rr.shuffle(perm)
    pi = dict(zip(letters, perm))
    swap_freq = {c: G.FREQ[pi[c]] for c in letters}
    probes = {"control": synth(ptexts, 6), "swap": synth(ptexts, 6, freq=swap_freq), "uniform": synth(ptexts, 6, uniform=True)}
    lw_idx = list(range(0, 300, 12))[:24]
    lw_feats = [feat(torch.from_numpy(test.wav(i))[None].to(DEV)) for i in lw_idx]
    g = torch.Generator().manual_seed(123)
    lw_noisy = []
    for i in lw_idx:
        w = torch.from_numpy(test.wav(i))
        nz = torch.randn(w.shape, generator=g)
        nz *= w.pow(2).mean().sqrt() / nz.pow(2).mean().sqrt() / 10.0
        lw_noisy.append(feat((w + nz)[None].to(DEV)))
    speech = [(f[0].mean(1) > f[0].mean(1).quantile(0.4)) for f in lw_feats]
    # fixed training batch for gradient flow: first 14 clips of the fixed train sample
    gb = tr_idx[:14]
    res = {"pi": pi, "checkpoints": {}}
    for ck_name in ["ckpt_u000000", "ckpt_u000500", "ckpt_u001000", "ckpt_u001500", "ckpt_u002000"]:
        p = RUN / f"{ck_name}.ckpt"
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
        model.load_state_dict(ck["model"])
        model.eval().to(DEV)
        r = {}
        # test + train CER
        th, tblank = decode_wavs(model, feat, [test.wav(i) for i in range(len(test))])
        hyps = [tok.decode(s) for s in th]
        refs = [it["text"] for it in test.items]
        trh, _ = decode_wavs(model, feat, [train.wav(i) for i in tr_idx])
        r["test_cer"] = round(cer(refs, hyps), 4)
        r["train_sample_cer"] = round(cer([train.items[i]["text"] for i in tr_idx], [tok.decode(s) for s in trh]), 4)
        r["test_blank_frame_pct"] = round(tblank, 1)
        r["test_distinct_hyp_pct"] = round(100 * len(set(hyps)) / len(hyps), 1)
        pred = Counter("".join(hyps))
        tot = sum(pred.values()) or 1
        r["predicted_symbol_pct"] = {c: round(100 * pred.get(c, 0) / tot, 1) for c in sorted(set(pred) | set(letters))}
        conf = {a: Counter() for a in letters}
        ins = Counter()
        for a, b in zip(refs, hyps):
            for x, y in align(a, b):
                if x is None:
                    ins[y] += 1
                else:
                    conf[x][y if y is not None else "<del>"] += 1
        r["per_symbol_accuracy_pct"] = {c: round(100 * conf[c][c] / max(sum(conf[c].values()), 1), 1) for c in letters}
        r["confusion"] = {c: dict(conf[c].most_common(4)) for c in letters}
        r["insertions"] = dict(ins.most_common(5))
        r["examples"] = [{"ref": a, "hyp": b, "cer": round(cer([a], [b]), 3)} for a, b in zip(refs[:300:30], hyps[:300:30])]
        # probes
        pr = {}
        for k, wavs in probes.items():
            ph, _ = decode_wavs(model, feat, wavs)
            ph = [tok.decode(s) for s in ph]
            pr[k] = {"cer_vs_text": round(cer(ptexts, ph), 4)}
            if k == "swap":
                pr[k]["cer_vs_pi_text"] = round(cer(["".join(pi[c] for c in t) for t in ptexts], ph), 4)
        r["probes"] = pr
        # representation
        per = {s: {"clean": [], "noisy": []} for s in STAGES}
        strides = {}
        for f, nf in zip(lw_feats, lw_noisy):
            for (n, a, st), (_, b, _) in zip(LW.stages(model, f), LW.stages(model, nf)):
                if n in per:
                    per[n]["clean"].append(a.float()); per[n]["noisy"].append(b.float()); strides[n] = st
        rep = {}
        for n, d in per.items():
            st = strides[n]
            masks = []
            for m, c in zip(speech, d["clean"]):
                mm = m[::st][: c.size(0)]
                if mm.numel() < c.size(0):
                    mm = torch.cat([mm, torch.zeros(c.size(0) - mm.numel(), dtype=torch.bool, device=mm.device)])
                masks.append(mm)
            rep[n] = LW.metrics(d["clean"], d["noisy"], masks)
        r["representation"] = rep
        # gradient flow on the fixed training batch (fp32, train mode, seeded dropout, no augmentation, no step)
        model.train()
        torch.manual_seed(0)
        wav, wl, tg, tl, _ = collate(train, gb, tok)
        loss = model.loss(feat(wav.to(DEV)), feature_lengths(wl).to(DEV), tg.to(DEV), tl.to(DEV),
                          rnnt_weight=0.0, ctc_weight=1.0)["total"]
        loss.backward()
        named = dict(model.named_parameters())
        g2, w2, bad = {}, {}, 0
        for n, prm in named.items():
            m = LWmod(n)
            if m is None:
                continue
            w2[m] = w2.get(m, 0.0) + float(prm.detach().pow(2).sum())
            if prm.grad is not None:
                if not torch.isfinite(prm.grad).all():
                    bad += 1
                    continue
                g2[m] = g2.get(m, 0.0) + float(prm.grad.pow(2).sum())
        upd = None
        if ck.get("opt") and ck["opt"]["state"]:
            pg = ck["opt"]["param_groups"][0]
            lr, (b1, b2), eps = pg["lr"], pg["betas"], pg["eps"]
            order = list(named.keys())
            u2 = {}
            for pid, stt in ck["opt"]["state"].items():
                n = order[pid]; m = LWmod(n); prm = named[n]
                if m is None or prm.grad is None or "exp_avg" not in stt:
                    continue
                step = float(stt["step"]) + 1
                ea = b1 * stt["exp_avg"].to(DEV) + (1 - b1) * prm.grad
                es = b2 * stt["exp_avg_sq"].to(DEV) + (1 - b2) * prm.grad.pow(2)
                u = lr * (ea / (1 - b1 ** step)) / ((es / (1 - b2 ** step)).sqrt() + eps)
                u2[m] = u2.get(m, 0.0) + float(u.pow(2).sum())
            upd = {m: round(math.sqrt(v) / max(math.sqrt(w2[m]), 1e-12), 7) for m, v in u2.items()}
        r["grad"] = {"loss": round(float(loss), 4), "total": round(math.sqrt(sum(g2.values())), 4),
                     "nonfinite_params": bad, "norm": {k: round(math.sqrt(v), 4) for k, v in g2.items()},
                     "adam_update_to_weight": upd}
        res["checkpoints"][ck_name] = r
        print(ck_name, "test", r["test_cer"], "train", r["train_sample_cer"], "blank", r["test_blank_frame_pct"],
              "probes", pr, "rank enc_input/block01", rep["enc_input"]["eff_rank"], rep["block01"]["eff_rank"],
              "retr block01", rep["block01"]["retrieval_pct"], flush=True)
        del model
        torch.cuda.empty_cache()
    # logged history
    hist = []
    for line in open(RUN / "diag_log.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d.get("kind") == "grad":
            hist.append({"update": d["update"], "preclip": d["grad_norm_total_preclip"], "clipped": d["clipped"],
                         "finite": d["grads_finite"], "skipped": d.get("step_skipped"), "scale": d.get("amp_scale"),
                         "sub_grad": d["grad_norm"].get("subsampling"),
                         "rel_update_sub": d["rel_update"].get("subsampling"),
                         "rel_update_b06": d["rel_update"].get("block_06")})
    res["logged_grad_history"] = hist
    res["logged_summary"] = {"records": len(hist), "clipped": sum(h["clipped"] for h in hist),
                             "nonfinite": sum(not h["finite"] for h in hist),
                             "amp_skipped": sum(bool(h["skipped"]) for h in hist),
                             "max_preclip": max((h["preclip"] for h in hist), default=None),
                             "min_scale": min((h["scale"] for h in hist if h["scale"]), default=None)}
    print(res["logged_summary"], flush=True)
    (ROOT / "experiments/rootcause/d1_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def LWmod(n):
    if n.startswith("subs."):
        return f"conv{int(n.split('.')[1]) + 1}"
    if n.startswith(("sub_norm.", "inp.")):
        return n.split(".")[0]
    if n.startswith("blocks."):
        return f"block{int(n.split('.')[1]) + 1:02d}"
    if n.startswith("out."):
        return "ctc_head"
    return None


if __name__ == "__main__":
    main()
