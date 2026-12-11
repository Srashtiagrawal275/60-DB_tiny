"""D7 (read-only, 2026-12-09): is the model's English tied to the NPTEL recording source?

All English training audio in E2/D4 (and E5/E6) is NPTEL lectures. Score existing checkpoints on English from three
sources: NPTEL held-out courses (v1_val_clean), People's Speech (v1_val; never trained on in E2/D4/E5/E6), Svarah
(Indian-accented English, fixed 400-clip sample of the frozen test set v1_test_svarah; diagnostic only, no training,
no selection). Per source:
  * script decision: Latin share of letter probability on speech frames (energy > median) and non-speech frames
  * greedy CER, % hypotheses mostly Latin
  * listening: own transcript vs nearest-length other transcript (same source), reversal penalty
Pre-registered reading (docs/ROOT_CAUSE_D7_RESULTS.md):
  source shortcut SUPPORTED if speech-frame Latin share is >= 80 % on NPTEL but <= 50 % on BOTH other sources;
  REFUTED if >= 80 % on both other sources; otherwise mixed.
Usage: python scripts/rc_d7_english_sources.py -> experiments/rootcause/d7_english_sources.json
"""
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio  # noqa: E402
from src.decoding.ctc import greedy_ids  # noqa: E402
from src.evaluation.metrics import cer  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPTS = {"D4_u3000 (9.5 h, lr 1e-4)": "experiments/rootcause/d4_lr1e-4/ckpt_u003000.ckpt",
         "E2_u3000 (9.5 h, lr 2.5e-4)": "experiments/diag/e2_test4_settings_v1clean/ckpt_u003000.ckpt",
         "E6_u7000 (293 h, lr 2.5e-4)": "experiments/diag/e6_resume_e5_3pass_pool293/ckpt_u007000.ckpt"}
SOURCES = [("NPTEL (trained source, held-out courses)", "v1_val_clean", "en_nptel"),
           ("People's Speech (unseen source)", "v1_val", "en_peoples_speech"),
           ("Svarah (unseen source, test sample)", "v1_test_svarah", "en_svarah")]
N = 400


def ctc_tok(model, f, ids):
    lg, ol = model(f, torch.tensor([f.size(1)], device=f.device))
    t = torch.tensor(ids, device=f.device)
    if len(t) == 0 or int(ol[0]) < len(t):
        return None
    return float(F.ctc_loss(lg.float().log_softmax(-1).transpose(0, 1), t[None], ol, torch.tensor([len(t)], device=f.device),
                            blank=0, reduction="sum")) / len(t)


@torch.no_grad()
def main():
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    packed = Path(dcfg["data_root"]) / "packed"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    feat = LogMel(80).to(DEV)
    sets = {}
    for label, sname, src in SOURCES:
        ds = PackedAudio(packed, sname)
        idx = [i for i, it in enumerate(ds.items) if it["source"] == src and 2.0 <= it["n"] / 16000 <= 15.0]
        pick = sorted(random.Random(7).sample(idx, min(N, len(idx))))
        srt = sorted(idx, key=lambda i: ds.items[i]["n"])
        pos = {i: k for k, i in enumerate(srt)}
        partner = {i: srt[pos[i] + 1] if pos[i] + 1 < len(srt) else srt[pos[i] - 1] for i in pick}
        sets[label] = (ds, pick, partner)
        print(label, "clips", len(pick), "of", len(idx), flush=True)
    out = {"n_per_source": N, "results": {}}
    for mname, path in CKPTS.items():
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
        model.load_state_dict(ck["model"])
        model.eval().to(DEV)
        res = {}
        for label, (ds, pick, partner) in sets.items():
            sp = [0.0, 0.0]; ns = [0.0, 0.0]
            refs, hyps, own, oth, rev, win = [], [], [], [], [], 0
            for i in pick:
                it = ds.items[i]
                w = torch.from_numpy(ds.wav(i))[None].to(DEV)
                f = feat(w)
                lg, ol = model(f, torch.tensor([f.size(1)], device=DEV))
                hyps.append(tok.decode(greedy_ids(lg, ol)[0])); refs.append(it["text"])
                e = f[0].mean(1)
                for acc, m in ((sp, e > e.quantile(0.5)), (ns, e < e.quantile(0.25))):
                    x = f[:, m]
                    if x.size(1) < 40:
                        continue
                    p = model(x, torch.tensor([x.size(1)], device=DEV))[0][0].float().softmax(-1)
                    acc[0] += float(p[:, latin].sum()); acc[1] += float(p[:, deva].sum())
                a = ctc_tok(model, f, tok.encode(it["text"]))
                b = ctc_tok(model, f, tok.encode(ds.items[partner[i]]["text"]))
                c = ctc_tok(model, feat(torch.flip(w, [1])), tok.encode(it["text"]))
                if None not in (a, b, c):
                    own.append(a); oth.append(b); rev.append(c); win += a < b
            lat_h = sum(1 for h in hyps if sum(ch.isascii() and ch.isalpha() for ch in h) > 0.5 * max(1, len(h.replace(" ", ""))))
            n = len(own)
            res[label] = {"clips": len(pick), "cer": round(cer(refs, hyps), 4),
                          "hyps_mostly_latin_pct": round(100 * lat_h / len(hyps), 1),
                          "latin_share_speech_frames_pct": round(100 * sp[0] / max(sp[0] + sp[1], 1e-9), 1),
                          "latin_share_nonspeech_frames_pct": round(100 * ns[0] / max(ns[0] + ns[1], 1e-9), 1),
                          "own_beats_other_pct": round(100 * win / max(n, 1), 1), "loss_own": round(sum(own) / max(n, 1), 3),
                          "loss_other": round(sum(oth) / max(n, 1), 3),
                          "reversal_penalty": round((sum(rev) - sum(own)) / max(n, 1), 3),
                          "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:: max(1, len(refs) // 4)][:4]]}
            print(mname, "|", label, {k: v for k, v in res[label].items() if k != "examples"}, flush=True)
        nptel, ps, sv = (res[l]["latin_share_speech_frames_pct"] for l, _, _ in SOURCES)
        verdict = ("SUPPORTED" if nptel >= 80 and ps <= 50 and sv <= 50 else
                   "REFUTED" if ps >= 80 and sv >= 80 else "MIXED")
        out["results"][mname] = {"per_source": res, "source_shortcut_language_decision": verdict}
        print(mname, "-> source shortcut (language decision):", verdict, flush=True)
        del model
        torch.cuda.empty_cache()
    (ROOT / "experiments/rootcause/d7_english_sources.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
