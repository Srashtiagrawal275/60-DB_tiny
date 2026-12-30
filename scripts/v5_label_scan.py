"""V5 step 2 (2026-12-18): scan every unique clip of the current training list (v4_full_w4) for text that does not match
its audio, using the final V4 model (u36200). Read-only: writes only experiments/v5/label_scan/.

Per clip (batched, CTC head, no decoding loop, so the whole 338 h takes minutes):
  ctc_loss_tok  CTC loss per reference token (high = the model finds the text unlikely for this audio)
  ctc_hyp       greedy CTC transcript
  len_ratio     characters of ctc_hyp / characters of the reference (well below 1 = the reference has text that is
                not in the audio, e.g. a misaligned segment; well above 1 = the reference is missing speech)
  cer           character error rate of ctc_hyp vs the reference
The flagging rule is decided AFTER looking at the distributions per source (report: summary.json); nothing is removed
by this script.

    .venv310gpu/Scripts/python scripts/v5_label_scan.py
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from demo_ui import load  # noqa: E402
from src.data.packed import PackedAudio, feature_lengths  # noqa: E402
from src.decoding.ctc import greedy_ids  # noqa: E402
from src.evaluation.metrics import edit_distance  # noqa: E402

CKPT = Path("C:/STT-60db-data-c/checkpoints/v4_full_run1/final_u036200.ckpt")
OUT = ROOT / "experiments" / "v5" / "label_scan"
BATCH_SECONDS = 240


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "scan.jsonl"
    assert not dst.exists(), f"{dst} exists"
    dev = "cuda"
    model, feat, tok, upd = load(CKPT, dev)
    ds = PackedAudio(Path("D:/STT-60db-data/packed"), "v4_full_w4")
    first = {}
    for i, it in enumerate(ds.items):
        first.setdefault(it["id"], i)
    order = sorted(first.values(), key=lambda i: ds.items[i]["n"])
    batches, cur, sec = [], [], 0.0
    for i in order:
        s = ds.items[i]["n"] / 16000
        if cur and (len(cur) + 1) * s > BATCH_SECONDS:
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    t0 = time.time()
    n_done = 0
    with open(dst, "w", encoding="utf-8") as fo, torch.no_grad():
        for bi, b in enumerate(batches):
            wavs = [torch.from_numpy(ds.wav(i)) for i in b]
            lens = torch.tensor([len(w) for w in wavs])
            x = torch.zeros(len(b), int(lens.max()))
            for j, w in enumerate(wavs):
                x[j, :len(w)] = w
            x = x.to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                f = feat(x)
                logits, ol = model(f, feature_lengths(lens).to(dev))
            lp = logits.float().log_softmax(-1)
            refs = [tok.encode(ds.items[i]["text"]) for i in b]
            tl = torch.tensor([len(r) for r in refs])
            tgt = torch.tensor([t for r in refs for t in r], dtype=torch.long)
            loss = F.ctc_loss(lp.transpose(0, 1), tgt.to(dev), ol, tl.to(dev), blank=0, reduction="none",
                              zero_infinity=True).cpu()
            hyps = greedy_ids(logits, ol, 0)
            for j, i in enumerate(b):
                it = ds.items[i]
                ref, hyp = it["text"], tok.decode(hyps[j])
                rec = {"id": it["id"], "source": it["source"], "language": it["language"], "sec": round(it["n"] / 16000, 2),
                       "ctc_loss_tok": round(float(loss[j]) / max(len(refs[j]), 1), 4),
                       "len_ratio": round(len(hyp.replace(" ", "")) / max(len(ref.replace(" ", "")), 1), 3),
                       "cer": round(edit_distance(list(ref), list(hyp)) / max(len(ref), 1), 4),
                       "ref": ref, "hyp": hyp}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += len(b)
            if bi % 200 == 0:
                print(f"{n_done}/{len(order)} clips, {time.time() - t0:.0f}s", flush=True)
    # per-source distributions
    by = defaultdict(list)
    for l in open(dst, encoding="utf-8"):
        r = json.loads(l)
        by[f"{r['source']}|{r['language']}"].append(r)
    S = {}
    for k, rs in sorted(by.items()):
        a = lambda key: np.array([r[key] for r in rs])  # noqa: E731
        lr, cl, ce = a("len_ratio"), a("ctc_loss_tok"), a("cer")
        S[k] = {"clips": len(rs), "hours": round(sum(r["sec"] for r in rs) / 3600, 2),
                "len_ratio_p1_p5_p50": [round(float(np.percentile(lr, q)), 3) for q in (1, 5, 50)],
                "ctc_loss_tok_p50_p95_p99": [round(float(np.percentile(cl, q)), 3) for q in (50, 95, 99)],
                "cer_p50_p95": [round(float(np.percentile(ce, q)), 3) for q in (50, 95)],
                "share_len_ratio_below_0.5": round(float((lr < 0.5).mean()), 4),
                "share_cer_above_0.6": round(float((ce > 0.6).mean()), 4)}
    (OUT / "summary.json").write_text(json.dumps({"ckpt": str(CKPT), "update": upd, "per_source": S}, indent=1),
                                      encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
