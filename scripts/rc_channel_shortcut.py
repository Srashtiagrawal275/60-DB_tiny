"""Root-cause audit, step 4 (read-only, 2026-12-08): does the model pick the output SCRIPT from the recording channel?

In our data, source predicts language: en = NPTEL, hi = Kathbath/Shrutilipi, hi-en = MUCS. A model that has not
learned acoustics can still lower CTC loss by recognising the channel (noise floor, microphone, codec) and emitting
that language's frequent letters. Test: feed ONLY the non-speech parts of each clip (frames below the clip's 25th
energy percentile, concatenated) and the speech parts separately, and measure the non-blank posterior mass on Latin
letters vs Devanagari. If the non-speech audio alone already selects the source's script, the model uses the channel.

Usage: python scripts/rc_channel_shortcut.py <ckpt> [<ckpt> ...] -> experiments/rootcause/channel_shortcut.json
"""
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def main():
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    ds = PackedAudio(Path(dcfg["data_root"]) / "packed", "v1_val_clean")
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    feat = LogMel(80).to(DEV)
    per_src = {}
    for i, it in enumerate(ds.items):
        if 3 <= it["n"] / 16000 <= 12:
            per_src.setdefault(it["source"], []).append(i)
    pick = {s: v[:: max(1, len(v) // 40)][:40] for s, v in per_src.items()}
    out = {"set": "v1_val_clean", "clips_per_source": {s: len(v) for s, v in pick.items()}, "checkpoints": {}}
    for path in sys.argv[1:]:
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
        model.load_state_dict(ck["model"])
        model.eval().to(DEV)
        res = {}
        for s, idx in pick.items():
            acc = {"nonspeech": [0.0, 0.0, 0.0], "speech": [0.0, 0.0, 0.0]}
            for i in idx:
                f = feat(torch.from_numpy(ds.wav(i))[None].to(DEV))
                e = f[0].mean(1)
                lo = e < e.quantile(0.25)
                hi = e > e.quantile(0.5)
                for name, m in (("nonspeech", lo), ("speech", hi)):
                    x = f[:, m]
                    if x.size(1) < 40:
                        continue
                    lg, ol = model(x, torch.tensor([x.size(1)], device=DEV))
                    p = lg[0].float().softmax(-1)
                    acc[name][0] += float(p[:, latin].sum())
                    acc[name][1] += float(p[:, deva].sum())
                    acc[name][2] += float(p[:, 0].sum())
            res[s] = {}
            for name, (la, de, bl) in acc.items():
                nb = la + de
                res[s][name] = {"latin_share_of_letters_pct": round(100 * la / max(nb, 1e-9), 1),
                                "blank_pct": round(100 * bl / max(la + de + bl, 1e-9), 1)}
        out["checkpoints"][path] = res
        print(path, json.dumps(res), flush=True)
    (ROOT / "experiments/rootcause/channel_shortcut.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
