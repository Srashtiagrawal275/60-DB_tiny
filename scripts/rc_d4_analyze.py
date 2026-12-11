"""D4 analysis (read-only, 2026-12-09). Answers two questions INDEPENDENTLY, on D4 (lr 1e-4) and E2 (lr 2.5e-4)
checkpoints at the same updates (0 / 1000 / 2000 / 3000), with pass rules fixed in configs/rc_d4_lr1e-4.yaml.

Q1  Does a lower learning rate prevent front-end collapse?
    24 fixed v1_val_clean clips (same as Stage 1): eff. rank, time variation, frame retrieval (20 dB noise), noise
    sensitivity for conv1 / conv2 / enc_input / block01 / block06 / block12; Adam update/weight per module on one
    fixed E2 training batch (no step); logged clipping / AMP history.
    PASS at u3000: enc_input eff_rank >= 5 AND block01 retrieval >= 5 %.
Q2  Does the model depend on speech acoustics rather than recording shortcuts?   (v1_val_clean, 2-15 s clips)
    a) own vs other transcript: CTC loss of the clip's transcript vs a same-language, nearest-length clip's transcript
    b) time reversal: own-transcript loss on the reversed waveform (same channel, spectrum, level, duration; speech
       content destroyed). A model that listens gets much worse; a channel/prior model barely changes.
    c) channel index: Latin share of letter probability on NON-speech frames per source; spread across sources
    PASS at u3000: own < other on >= 75 % of clips in every language AND reversal penalty >= 0.5 nats/token.
    Secondary: channel index <= 20 points.
Usage: python scripts/rc_d4_analyze.py -> experiments/rootcause/d4_analysis.json
"""
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import rc_layerwise as LW  # noqa: E402
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUNS = {"E2_lr2.5e-4": ROOT / "experiments/diag/e2_test4_settings_v1clean",
        "D4_lr1e-4": ROOT / "experiments/rootcause/d4_lr1e-4"}
UPDATES = [0, 1000, 2000, 3000]
STAGES = ["conv1", "conv2", "enc_input", "block01", "block06", "block12"]


def modname(n):
    if n.startswith("subs."):
        return f"conv{int(n.split('.')[1]) + 1}"
    if n.startswith(("sub_norm.", "inp.")):
        return n.split(".")[0]
    if n.startswith("blocks."):
        return f"block{int(n.split('.')[1]) + 1:02d}"
    if n.startswith("out."):
        return "ctc_head"
    return None


def ctc_tok(model, f, ids):
    lg, ol = model(f, torch.tensor([f.size(1)], device=f.device))
    t = torch.tensor(ids, device=f.device)
    if len(t) == 0 or int(ol[0]) < len(t):
        return None
    return float(F.ctc_loss(lg.float().log_softmax(-1).transpose(0, 1), t[None], ol, torch.tensor([len(t)], device=f.device),
                            blank=0, reduction="sum")) / len(t)


@torch.no_grad()
def q2(model, feat, ds, tok, pick, partner, latin, deva, ch_pick):
    by = {}
    for i in pick:
        it = ds.items[i]
        w = torch.from_numpy(ds.wav(i))[None].to(DEV)
        f, fr = feat(w), feat(torch.flip(w, [1]))
        own, oth = tok.encode(it["text"]), tok.encode(ds.items[partner[i]]["text"])
        a, b, c = ctc_tok(model, f, own), ctc_tok(model, f, oth), ctc_tok(model, fr, own)
        if None in (a, b, c):
            continue
        r = by.setdefault(it["language"], {"own": [], "other": [], "rev": [], "win": 0})
        r["own"].append(a); r["other"].append(b); r["rev"].append(c); r["win"] += a < b
    out = {}
    for l, r in sorted(by.items()):
        n = len(r["own"])
        out[l] = {"clips": n, "loss_own": round(sum(r["own"]) / n, 3), "loss_other": round(sum(r["other"]) / n, 3),
                  "own_beats_other_pct": round(100 * r["win"] / n, 1), "loss_own_reversed": round(sum(r["rev"]) / n, 3),
                  "reversal_penalty": round((sum(r["rev"]) - sum(r["own"])) / n, 3)}
    ch = {}
    for s, idx in ch_pick.items():
        acc = {"nonspeech": [0.0, 0.0], "speech": [0.0, 0.0]}
        for i in idx:
            f = feat(torch.from_numpy(ds.wav(i))[None].to(DEV))
            e = f[0].mean(1)
            for name, m in (("nonspeech", e < e.quantile(0.25)), ("speech", e > e.quantile(0.5))):
                x = f[:, m]
                if x.size(1) < 40:
                    continue
                p = model(x, torch.tensor([x.size(1)], device=DEV))[0][0].float().softmax(-1)
                acc[name][0] += float(p[:, latin].sum()); acc[name][1] += float(p[:, deva].sum())
        ch[s] = {k: round(100 * v[0] / max(v[0] + v[1], 1e-9), 1) for k, v in acc.items()}
    ns = [v["nonspeech"] for v in ch.values()]
    return out, {"latin_share_pct": ch, "channel_index_points": round(max(ns) - min(ns), 1)}


def main():
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    packed = Path(dcfg["data_root"]) / "packed"
    val = PackedAudio(packed, "v1_val_clean")
    train = PackedAudio(packed, "v1_e2_train_clean", max_seconds=20, min_seconds=0.5)
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    feat = LogMel(80).to(DEV)
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    # Q2 clip choice (fixed): 400 clips of 2-15 s; partner = same language, nearest length
    idx = [i for i in range(len(val)) if 2.0 <= val.seconds(i) <= 15.0]
    pick = random.Random(7).sample(idx, min(400, len(idx)))
    by_lang = {}
    for i in idx:
        by_lang.setdefault(val.items[i]["language"], []).append(i)
    partner = {}
    for l, v in by_lang.items():
        v.sort(key=lambda i: val.items[i]["n"])
        for k, i in enumerate(v):
            partner[i] = v[k + 1] if k + 1 < len(v) else v[k - 1]
    per_src = {}
    for i, it in enumerate(val.items):
        if 3 <= it["n"] / 16000 <= 12:
            per_src.setdefault(it["source"], []).append(i)
    ch_pick = {s: v[:: max(1, len(v) // 40)][:40] for s, v in per_src.items()}
    # Q1 clips (same as Stage 1) + noisy copies
    lw_idx = LW.pick_clips(val)
    g = torch.Generator().manual_seed(123)
    feats, nfeats = [], []
    for i in lw_idx:
        w = torch.from_numpy(val.wav(i))
        nz = torch.randn(w.shape, generator=g)
        nz *= w.pow(2).mean().sqrt() / nz.pow(2).mean().sqrt() / 10.0
        feats.append(feat(w[None].to(DEV))); nfeats.append(feat((w + nz)[None].to(DEV)))
    speech = [(f[0].mean(1) > f[0].mean(1).quantile(0.4)) for f in feats]
    gb = sorted(random.Random(11).sample(range(len(train)), 14))
    res = {"q2_clips": len(pick), "runs": {}}
    init = {}
    for run, rdir in RUNS.items():
        res["runs"][run] = {}
        for u in UPDATES:
            p = rdir / f"ckpt_u{u:06d}.ckpt"
            if not p.exists():
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
            model.load_state_dict(ck["model"])
            if u == 0:
                init[run] = {k: v.clone() for k, v in ck["model"].items()}
            model.eval().to(DEV)
            r = {}
            # ---- Q1 representation
            per = {s: {"clean": [], "noisy": []} for s in STAGES}
            st_of = {}
            for f, nf in zip(feats, nfeats):
                for (n, a, st), (_, b, _) in zip(LW.stages(model, f), LW.stages(model, nf)):
                    if n in per:
                        per[n]["clean"].append(a.float()); per[n]["noisy"].append(b.float()); st_of[n] = st
            rep = {}
            for n, d in per.items():
                masks = []
                for m, c in zip(speech, d["clean"]):
                    mm = m[::st_of[n]][: c.size(0)]
                    if mm.numel() < c.size(0):
                        mm = torch.cat([mm, torch.zeros(c.size(0) - mm.numel(), dtype=torch.bool, device=mm.device)])
                    masks.append(mm)
                rep[n] = LW.metrics(d["clean"], d["noisy"], masks)
            r["q1_representation"] = rep
            # ---- Q2
            r["q2_listening"], r["q2_channel"] = q2(model, feat, val, tok, pick, partner, latin, deva, ch_pick)
            # ---- Q1 gradients / Adam update on a fixed training batch (fp32, seeded dropout, no step)
            model.train()
            torch.manual_seed(0)
            wav, wl, tg, tl, _ = collate(train, gb, tok)
            loss = model.loss(feat(wav.to(DEV)), feature_lengths(wl).to(DEV), tg.to(DEV), tl.to(DEV),
                              rnnt_weight=0.0, ctc_weight=1.0)["total"]
            loss.backward()
            named = dict(model.named_parameters())
            g2, w2 = {}, {}
            for n, prm in named.items():
                m = modname(n)
                if m is None:
                    continue
                w2[m] = w2.get(m, 0.0) + float(prm.detach().pow(2).sum())
                if prm.grad is not None and torch.isfinite(prm.grad).all():
                    g2[m] = g2.get(m, 0.0) + float(prm.grad.pow(2).sum())
            upd = None
            if ck.get("opt") and ck["opt"]["state"]:
                pg = ck["opt"]["param_groups"][0]
                lr, (b1, b2), eps = pg["lr"], pg["betas"], pg["eps"]
                order = list(named.keys())
                u2 = {}
                for pid, stt in ck["opt"]["state"].items():
                    n = order[pid]; m = modname(n); prm = named[n]
                    if m is None or prm.grad is None or "exp_avg" not in stt:
                        continue
                    step = float(stt["step"]) + 1
                    ea = b1 * stt["exp_avg"].to(DEV) + (1 - b1) * prm.grad
                    es = b2 * stt["exp_avg_sq"].to(DEV) + (1 - b2) * prm.grad.pow(2)
                    uu = lr * (ea / (1 - b1 ** step)) / ((es / (1 - b2 ** step)).sqrt() + eps)
                    u2[m] = u2.get(m, 0.0) + float(uu.pow(2).sum())
                upd = {m: round(math.sqrt(v) / max(math.sqrt(w2[m]), 1e-12), 7) for m, v in u2.items()}
            r["q1_grad"] = {"loss": round(float(loss), 4), "norm": {k: round(math.sqrt(v), 4) for k, v in g2.items()},
                            "adam_update_to_weight": upd}
            res["runs"][run][f"u{u}"] = r
            L = r["q2_listening"]
            print(run, u, "| Q1 enc_in rank", rep["enc_input"]["eff_rank"], "b01 retr", rep["block01"]["retrieval_pct"],
                  "| Q2 own>other", {l: v["own_beats_other_pct"] for l, v in L.items()},
                  "rev pen", {l: v["reversal_penalty"] for l, v in L.items()},
                  "ch idx", r["q2_channel"]["channel_index_points"], flush=True)
            del model
            torch.cuda.empty_cache()
        # logged history + val CER
        hist = {}
        for line in open(rdir / "diag_log.jsonl", encoding="utf-8"):
            d = json.loads(line)
            if d.get("kind") == "grad":
                k = (d["update"] - 1) // 500 * 500
                h = hist.setdefault(k, {"records": 0, "clipped": 0, "nonfinite": 0, "skipped": 0, "max_preclip": 0.0,
                                        "max_sub_grad": 0.0, "min_scale": 1e12})
                h["records"] += 1; h["clipped"] += d["clipped"]; h["nonfinite"] += not d["grads_finite"]
                h["skipped"] += bool(d.get("step_skipped")); h["max_preclip"] = max(h["max_preclip"], d["grad_norm_total_preclip"])
                h["max_sub_grad"] = max(h["max_sub_grad"], d["grad_norm"].get("subsampling", 0.0))
                h["min_scale"] = min(h["min_scale"], d.get("amp_scale") or 1e12)
        res["runs"][run]["logged_grad_per_500"] = hist
        cer = {}
        for line in open(rdir / "train_log.jsonl", encoding="utf-8"):
            d = json.loads(line)
            if "eval_update" in d and "extra_eval" in d:
                e = d["extra_eval"]["v1_val_clean"]
                cer[d["eval_update"]] = {"clean_cer": e["macro"]["cer"],
                                         "per_lang": {k: v["cer"] for k, v in e["per_language"].items()},
                                         "distinct_pct": e["diversity"]["overall"]["unique_pct"], "v1_val_cer": d["macro"]["cer"]}
        res["runs"][run]["val_cer"] = cer
    if len(init) == 2:
        a, b = init.values()
        res["u0_weights_identical"] = all(torch.equal(a[k], b[k]) for k in a)
    # verdicts
    v = {}
    for run in RUNS:
        r = res["runs"][run].get("u3000")
        if not r:
            continue
        rep, L, ch = r["q1_representation"], r["q2_listening"], r["q2_channel"]
        v[run] = {"Q1_pass": rep["enc_input"]["eff_rank"] >= 5 and rep["block01"]["retrieval_pct"] >= 5,
                  "Q2_pass": all(x["own_beats_other_pct"] >= 75 for x in L.values())
                  and all(x["reversal_penalty"] >= 0.5 for x in L.values()),
                  "Q2_secondary_channel_ok": ch["channel_index_points"] <= 20}
    res["verdicts_u3000"] = v
    print("u0 identical:", res.get("u0_weights_identical"), "| verdicts:", v, flush=True)
    (ROOT / "experiments/rootcause/d4_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
