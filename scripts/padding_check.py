"""Padding / length correctness test (read-only), with the real final_u036200 model and real training code paths.
For clips of very different lengths, compare each clip ALONE (no padding) vs inside a PADDED batch:
  - feature frames, encoder output lengths, encoder outputs on the valid frames
  - CTC and RNN-T loss (batch loss * tokens must equal the sum of the single-clip losses * tokens)
  - greedy transcripts
Also: feature_lengths == LogMel frames; output_lengths formula == encoder's returned lengths; no truncation.
    .venv310gpu/Scripts/python scripts/padding_check.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from demo_ui import load  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402

CKPT = Path("C:/STT-60db-data-c/checkpoints/v4_full_run1/final_u036200.ckpt")
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, feat, tok, upd = load(CKPT, dev)
model.eval()
ds = PackedAudio(Path("D:/STT-60db-data/packed"), "v3_eval_vaani")
order = sorted(range(len(ds)), key=lambda i: ds.items[i]["n"])
idx = [order[5], order[len(order) // 3], order[2 * len(order) // 3], order[-3]]   # short ... longest
print("clip seconds:", [round(ds.items[i]["n"] / 16000, 2) for i in idx])
ok = True


def chk(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


with torch.no_grad():
    wav, wl, tg, tl, items = collate(ds, idx, tok)
    chk("collate keeps true audio lengths", wl.tolist() == [it["n"] for it in items])
    chk("padding only up to the longest clip", wav.size(1) == max(wl.tolist()))
    chk("padding values are exactly zero", all(float(wav[b, wl[b]:].abs().sum()) == 0 for b in range(len(idx))))
    chk("transcripts concatenated without padding", len(tg) == sum(tl.tolist()) and tg.tolist() ==
        [t for it in items for t in tok.encode(it["text"])])
    chk("no truncation: decoded audio == stored clip", all(torch.equal(wav[b, :wl[b]], torch.from_numpy(ds.wav(i)))
                                                         for b, i in enumerate(idx)))
    F = feat(wav.to(dev)); fl = feature_lengths(wl)
    chk("feature_lengths == LogMel frames of each clip alone",
        all(int(fl[b]) == feat(torch.from_numpy(ds.wav(i))[None].to(dev)).size(1) for b, i in enumerate(idx)))
    enc_b, ol_b = model.encode(F, fl.to(dev))
    chk("encoder lengths == output_lengths formula", ol_b.cpu().tolist() == model.output_lengths(fl).tolist())
    loss_b = model.loss(F, fl.to(dev), tg.to(dev), tl.to(dev), 1.0, 0.3)
    s_ctc = s_rnnt = 0.0
    hyp_b = model.greedy_rnnt(F, fl.to(dev))
    maxdiff = 0.0
    for b, i in enumerate(idx):
        w1 = torch.from_numpy(ds.wav(i))[None].to(dev)
        F1 = feat(w1); fl1 = feature_lengths(torch.tensor([w1.size(1)]))
        e1, o1 = model.encode(F1, fl1.to(dev))
        chk(f"clip {b}: same encoder length alone vs batched ({int(o1)} vs {int(ol_b[b])})", int(o1) == int(ol_b[b]))
        d = float((e1[0] - enc_b[b, :int(o1)]).abs().max()); maxdiff = max(maxdiff, d)
        t1 = torch.tensor(tok.encode(items[b]["text"])); n1 = len(t1)
        l1 = model.loss(F1, fl1.to(dev), t1.to(dev), torch.tensor([n1]).to(dev), 1.0, 0.3)
        s_ctc += float(l1["ctc"]) * n1; s_rnnt += float(l1["rnnt"]) * n1
        h1 = model.greedy_rnnt(F1, fl1.to(dev))[0]
        chk(f"clip {b}: same transcript alone vs batched", h1 == hyp_b[b])
    print(f"max |encoder output alone - batched| on valid frames = {maxdiff:.2e}")
    chk("encoder outputs match on valid frames (< 1e-3)", maxdiff < 1e-3)
    N = float(tl.sum())
    rc, rr = s_ctc / (float(loss_b["ctc"]) * N), s_rnnt / (float(loss_b["rnnt"]) * N)
    print(f"sum of single-clip losses / batch loss: CTC {rc:.6f}  RNN-T {rr:.6f}  (1.0 = padding contributes nothing)")
    chk("CTC loss ignores padding", abs(rc - 1) < 1e-3)
    chk("RNN-T loss ignores padding (correct input + target lengths)", abs(rr - 1) < 1e-3)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
