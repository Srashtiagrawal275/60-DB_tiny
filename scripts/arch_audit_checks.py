"""Architecture-redesign audit checks (2026-12-14). READ-ONLY: no training, no data or checkpoint changes.

Q1/Q9  CTC feasibility margin on v3_gate_train: encoder frames (4x, as h_v2_4x) / (labels + repeats), per language.
Q12    Decoding: greedy CTC vs CTC prefix beam search (width 8, no LM) with the V3 u4000 checkpoint on Vaani eval
       (200 clips per language) - is greedy decoding a separate failure?
Q11    Training-set fit without augmentation (eval path) is measured in the gate follow-up (train CER = test CER).
Output: experiments/arch_redesign/audit_checks.json
"""
import collections
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import rc_d6_svarah_eval as E  # noqa: E402
from src.evaluation.metrics import cer, wer  # noqa: E402

OUT = ROOT / "experiments" / "arch_redesign" / "audit_checks.json"
PACKED = Path("D:/STT-60db-data/packed")


def frames_4x(n):
    f = 0 if n < 400 else (n - 400) // 160 + 1
    for _ in range(2):
        f = 0 if f <= 0 else (f - 1) // 2 + 1
    return f


def prefix_beam(logp, beam=8, blank=0):
    """CTC prefix beam search over (T,V) log-probs; returns best label sequence."""
    T, V = logp.shape
    beams = {(): (0.0, -math.inf)}  # prefix -> (log p ending in blank, log p ending in non-blank)
    lse = np.logaddexp
    top = np.argsort(-logp, axis=1)[:, :12]
    for t in range(T):
        nb = collections.defaultdict(lambda: (-math.inf, -math.inf))
        for pre, (pb, pnb) in beams.items():
            for c in top[t]:
                p = logp[t, c]
                if c == blank:
                    b_, n_ = nb[pre]
                    nb[pre] = (lse(b_, lse(pb, pnb) + p), n_)
                    continue
                new = pre + (int(c),)
                b_, n_ = nb[new]
                if pre and pre[-1] == c:
                    nb[new] = (b_, lse(n_, pb + p))
                    b2, n2 = nb[pre]
                    nb[pre] = (b2, lse(n2, pnb + p))
                else:
                    nb[new] = (b_, lse(n_, lse(pb, pnb) + p))
        beams = dict(sorted(nb.items(), key=lambda kv: -lse(*kv[1]))[:beam])
    return list(max(beams.items(), key=lambda kv: lse(*kv[1]))[0])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assert not OUT.exists(), f"{OUT} exists; refusing to overwrite"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    res = {}
    # ---- Q1/Q9 frames per label
    tr = E.PackedAudio(PACKED, "v3_gate_train")
    ratios = collections.defaultdict(list)
    for it in tr.items:
        ids = tok.encode(it["text"])
        need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        ratios[it["language"]].append(frames_4x(it["n"]) / max(need, 1))
    res["frames_per_needed_label_4x"] = {L: {"clips": len(v), "infeasible_lt_1": int(sum(x < 1 for x in v)),
                                             "p1": round(float(np.percentile(v, 1)), 2),
                                             "p50": round(float(np.median(v)), 2)} for L, v in ratios.items()}
    # ---- Q12 greedy vs beam
    ck = torch.load(ROOT / "experiments/v3/gate_run/ckpt_u004000.ckpt", map_location="cpu", weights_only=False)
    m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
    feat = E.LogMel(80).to(E.DEV)
    ev = E.PackedAudio(PACKED, "v3_eval_vaani")
    rng = random.Random(0)
    res["greedy_vs_beam8_vaani_eval"] = {}
    for L in ("hi", "hi-en", "en"):
        idx = rng.sample([i for i, it in enumerate(ev.items) if it["language"] == L], 200)
        refs, g, b, blank, rep = [], [], [], [], []
        for i in idx:
            with torch.no_grad():
                f = feat(torch.from_numpy(ev.wav(i).copy())[None].to(E.DEV))
                lg, ol = m(f, torch.tensor([f.size(1)], device=E.DEV))
            lp = lg[0, :int(ol[0])].float().log_softmax(-1).cpu().numpy()
            am = lp.argmax(1)
            blank.append(float((am == 0).mean()))
            gi = [int(c) for k, c in enumerate(am) if c != 0 and (k == 0 or c != am[k - 1])]
            rep.append(sum(x == y for x, y in zip(gi, gi[1:])) / max(len(gi) - 1, 1))
            refs.append(ev.items[i]["text"]); g.append(tok.decode(gi)); b.append(tok.decode(prefix_beam(lp)))
        res["greedy_vs_beam8_vaani_eval"][L] = {
            "clips": 200, "greedy_cer": round(cer(refs, g), 4), "beam8_cer": round(cer(refs, b), 4),
            "greedy_wer": round(wer(refs, g), 4), "beam8_wer": round(wer(refs, b), 4),
            "blank_frame_pct": round(100 * float(np.mean(blank)), 1),
            "adjacent_repeat_token_pct": round(100 * float(np.mean(rep)), 2),
            "examples": [{"ref": r, "greedy": x} for r, x in list(zip(refs, g))[:4]]}
        print(L, {k: v for k, v in res["greedy_vs_beam8_vaani_eval"][L].items() if k != "examples"}, flush=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["frames_per_needed_label_4x"]))


if __name__ == "__main__":
    main()
