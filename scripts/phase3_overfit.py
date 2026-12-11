"""Phase 3 gate: deliberately overfit a tiny mixed-language batch (spec 9.1, gate 8).

Takes a few short clips per language from the development samples (training-split
subset), builds a tokenizer + CMVN from them, trains a randomly initialized model and
checks that greedy-decoded CER on the SAME batch goes to ~0. This proves the
features -> model -> CTC -> decoding pipeline can learn; it says nothing about accuracy.

Usage: python scripts/phase3_overfit.py [preset] [clips_per_lang] [max_steps] [max_seconds]
"""
import json
import sys
import time
from pathlib import Path


import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.dev_samples import load_dev_samples  # noqa: E402
from src.decoding.ctc import greedy_decode  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from src.models.dscnn_gru import DSCNNGRUCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402


def main():
    preset = sys.argv[1] if len(sys.argv) > 1 else "small"
    per_lang = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    max_seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
    torch.manual_seed(1234)
    mcfg = yaml.safe_load(open(ROOT / "configs/model.yaml", encoding="utf-8"))
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    items = load_dev_samples(dcfg["data_root"], max_per_source=per_lang, max_seconds=max_seconds)
    langs = sorted({it["language"] for it in items})
    print(f"batch: {len(items)} clips, languages {langs}, "
          f"{sum(len(i['wav']) for i in items) / 16000:.1f} s audio")

    tok = Tokenizer.build([it["text"] for it in items], mode=mcfg["tokenizer"]["mode"])
    fe = LogMel(mcfg["features"]["n_mels"])
    feats = [fe(torch.from_numpy(it["wav"])[None])[0] for it in items]
    allf = torch.cat(feats)
    lens = torch.tensor([f.size(0) for f in feats])
    X = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    tgts = [torch.tensor(tok.encode(it["text"])) for it in items]
    tlens = torch.tensor([len(t) for t in tgts])
    Y = torch.cat(tgts)

    p = dict(mcfg["presets"][preset], dropout=0.0)  # no regularization: we WANT to overfit
    model = DSCNNGRUCTC(mcfg["features"]["n_mels"], len(tok), **p)
    model.set_cmvn(allf.mean(0), allf.std(0))
    out_lens = model.output_lengths(lens)
    assert (out_lens >= tlens).all(), "some targets longer than model output (CTC infeasible)"
    print(f"preset={preset} params={model.num_params():,} vocab={len(tok)} "
          f"max_target={int(tlens.max())} min_frames_over_target={float((out_lens / tlens).min()):.2f}")

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    refs = [it["text"] for it in items]
    log, t0 = [], time.time()
    for step in range(1, max_steps + 1):
        model.train()
        logits, ol = model(X, lens)
        loss = ctc(logits.log_softmax(-1).transpose(0, 1), Y, ol, tlens)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                hyp = greedy_decode(*model(X, lens), tok)
            cer = metrics.cer(refs, hyp)
            log.append({"step": step, "loss": round(loss.item(), 4), "cer": round(cer, 4),
                        "grad_norm": round(float(gn), 3), "sec": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
            if not torch.isfinite(loss):
                raise SystemExit("NaN/inf loss")
            if cer < 0.01:
                break
    out = ROOT / "experiments/phase3_overfit"
    out.mkdir(parents=True, exist_ok=True)
    res = {"preset": preset, "params": model.num_params(), "vocab": len(tok), "clips": len(items),
           "languages": langs, "final": log[-1], "passed": log[-1]["cer"] < 0.05, "log": log,
           "examples": [{"lang": it["language"], "ref": r, "hyp": h}
                        for it, r, h in zip(items, refs, hyp)]}
    (out / f"overfit_{preset}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    print("PASSED" if res["passed"] else "NOT PASSED", "->", out / f"overfit_{preset}.json")
    for e in res["examples"][:6]:
        print(f"  [{e['lang']}] ref: {e['ref'][:70]}\n        hyp: {e['hyp'][:70]}")


if __name__ == "__main__":
    main()
