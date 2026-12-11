"""Diagnostic (read-only, 2026-12-08): is the problem in the model/pipeline or in the dataset?

Test A "is the model listening?": for N clips, CTC loss per token of
   (1) the clip's own transcript, (2) the transcript of a different clip of similar length (same language),
   (3) its own transcript with the audio replaced by silence (CMVN-mean features).
   A model that uses the audio has loss(1) << loss(2). If loss(1) ~ loss(2) ~ loss(3) the model ignores the
   audio (only a letter prior), or audio and transcripts are not paired correctly.
   Run on training clips AND validation clips: broken pairing in the data would show on both.
Test B "fp16 feature overflow": training computes log-Mel features inside torch.autocast (fp16). fp16 max is
   65504; count clips whose mel energies exceed it (-> inf features) and the fp16-vs-fp32 feature difference.

Usage: python scripts/diag_listening.py <run_dir> <ckpt> <n_clips>
Writes <run_dir>/diag_listening_<ckpt>.json. Does not modify the run or any data.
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
from src.data.packed import PackedAudio, feature_lengths  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402


def ctc_per_tok(model, f, tg):
    fl = torch.tensor([f.size(1)], device=f.device)
    logits, ol = model(f, fl)
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    t = torch.tensor(tg, device=f.device)
    if len(t) == 0 or int(ol[0]) < len(t):
        return None
    l = F.ctc_loss(lp, t[None], ol, torch.tensor([len(t)], device=f.device), blank=0, reduction="sum")
    return float(l) / len(t)


@torch.no_grad()
def test_a(model, feat, ds, tok, n, seed, dev):
    rng = random.Random(seed)
    idx = [i for i in range(len(ds)) if 2.0 <= ds.seconds(i) <= 15.0]
    pick = rng.sample(idx, min(n, len(idx)))
    # partner = a clip of the same language with the closest length (not itself)
    by_lang = {}
    for i in idx:
        by_lang.setdefault(ds.items[i]["language"], []).append(i)
    for l in by_lang:
        by_lang[l].sort(key=lambda i: ds.items[i]["n"])
    pos = {i: (l, k) for l, v in by_lang.items() for k, i in enumerate(v)}
    res = {}
    for i in pick:
        it = ds.items[i]
        l, k = pos[i]
        lst = by_lang[l]
        j = lst[k + 1] if k + 1 < len(lst) else lst[k - 1]
        wav = torch.from_numpy(ds.wav(i))[None].to(dev)
        f = feat(wav)
        own = tok.encode(it["text"])
        other = tok.encode(ds.items[j]["text"])
        sil = model.cmvn_mean[None, None, :].expand_as(f).contiguous()
        a, b, c = ctc_per_tok(model, f, own), ctc_per_tok(model, f, other), ctc_per_tok(model, sil, own)
        if None in (a, b, c):
            continue
        r = res.setdefault(it["language"], {"own": [], "other": [], "silence": [], "own_lt_other": 0})
        r["own"].append(a); r["other"].append(b); r["silence"].append(c)
        r["own_lt_other"] += a < b
    out = {}
    for l, r in sorted(res.items()):
        m = len(r["own"])
        out[l] = {"clips": m, "loss_own": round(sum(r["own"]) / m, 3), "loss_other_clip_text": round(sum(r["other"]) / m, 3),
                  "loss_silence_input": round(sum(r["silence"]) / m, 3),
                  "pct_own_lower_than_other": round(100 * r["own_lt_other"] / m, 1)}
    return out


@torch.no_grad()
def test_b(feat, ds, n, seed, dev):
    rng = random.Random(seed)
    pick = rng.sample(range(len(ds)), min(n, len(ds)))
    over, max_e, max_diff, by_src = 0, 0.0, 0.0, {}
    for i in pick:
        wav = torch.from_numpy(ds.wav(i))[None].to(dev)
        frames = wav.unfold(-1, feat.win, feat.hop) * feat.window
        mel = torch.fft.rfft(frames, n=feat.n_fft).abs().pow(2) @ feat.fb.T     # fp32 mel energies
        e = float(mel.max())
        max_e = max(max_e, e)
        with torch.autocast(device_type="cuda", enabled=True):
            f16 = feat(wav)
        f32 = feat(wav)
        bad = not bool(torch.isfinite(f16).all())
        s = ds.items[i]["source"]
        d = by_src.setdefault(s, {"clips": 0, "clips_energy_gt_65504": 0, "clips_nonfinite_fp16_feats": 0, "max_mel_energy": 0.0})
        d["clips"] += 1
        d["clips_energy_gt_65504"] += e > 65504
        d["clips_nonfinite_fp16_feats"] += bad
        d["max_mel_energy"] = round(max(d["max_mel_energy"], e), 1)
        over += e > 65504
        if not bad:
            max_diff = max(max_diff, float((f16.float() - f32).abs().max()))
    return {"clips": len(pick), "clips_energy_gt_fp16_max": over, "max_mel_energy": round(max_e, 1),
            "max_abs_logmel_diff_fp16_vs_fp32_finite_clips": round(max_diff, 4), "by_source": by_src}


def main():
    run, ck_name, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    packed = Path(dcfg["data_root"]) / "packed"
    ck = torch.load(run / ck_name, map_location="cpu", weights_only=False)
    tok = Tokenizer.load(run / "tokenizer.json")
    model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
    model.load_state_dict(ck["model"])
    model.eval().to(dev)
    feat = LogMel(ck["n_mels"]).to(dev)
    out = {"ckpt": ck_name}
    for name in ["v1_val_clean", "v1_clean_pool"]:
        ds = PackedAudio(packed, name, max_seconds=20)
        out[f"A_{name}"] = test_a(model, feat, ds, tok, n, 7, dev)
        print(name, json.dumps(out[f"A_{name}"], ensure_ascii=False), flush=True)
    ds = PackedAudio(packed, "v1_clean_pool", max_seconds=20)
    out["B_fp16_features_v1_clean_pool"] = test_b(feat, ds, 3000, 11, dev)
    print(json.dumps(out["B_fp16_features_v1_clean_pool"]), flush=True)
    (run / f"diag_listening_{ck_name.replace('.ckpt', '')}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
