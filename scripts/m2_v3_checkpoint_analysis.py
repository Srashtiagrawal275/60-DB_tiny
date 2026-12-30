"""Phase 3 analysis of the Model 2 V3 run (experiments/v3_zf2/m2_v3_r1_20261215): per kept checkpoint.

Read-only on checkpoints (sha256 before/after recorded). No training. Run AFTER training ends (uses the GPU).
For each checkpoint in <run>/ckpt_u*.ckpt:
  1. Validation loss (eval mode, no augmentation): RNN-T and CTC loss per target token on the FULL v1_val,
     v3_eval_vaani and v3_eval_nisp, per language; and on a fixed training sample (every 100th clip of
     v3_gate_train) so train-vs-held-out loss is compared under identical conditions.
  2. Burst emission (same method as scripts/rnnt_alignment_diag.py): RNN-T Viterbi alignment of the reference
     and greedy (max 5) decoding on every 8th v3_eval_vaani clip, every 4th v3_eval_nisp clip and the training
     sample; agreement of RNN-T token time with the CTC head's forced alignment.
  3. Repetition / looping on the trainer's own evaluation hypotheses (hyps/uXXXXXX_<set>_<decoder>.jsonl), using
     the same rules as scripts/model1_beam_search_eval.py (text_stats).

    python scripts/m2_v3_checkpoint_analysis.py experiments/v3_zf2/m2_v3_r1_20261215/run
"""
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from model1_beam_search_eval import text_stats  # noqa: E402
from rnnt_alignment_diag import ctc_viterbi, frame_stats, rnnt_viterbi  # noqa: E402
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402
from src.models.zipformer2.asr_model import BLANK, Zipformer2Transducer  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

PACKED = Path("D:/STT-60db-data/packed")
LOSS_SETS = {"v1_val": 1, "v3_eval_vaani": 1, "v3_eval_nisp": 1, "v3_gate_train": 100}
BURST_SETS = {"v3_eval_vaani": 8, "v3_eval_nisp": 4, "v3_gate_train": 100}
FRAME_MS = 40.0


@torch.no_grad()
def greedy_frames(m, enc, max_symbols=5):
    """device-aware copy of rnnt_alignment_diag.greedy_frames (same rule)."""
    st = m.init_decoder_state(1, enc.device)
    ep = m.joiner.encoder_proj(enc)
    frames = []
    for t in range(enc.size(0)):
        for _ in range(max_symbols):
            k = int(m.joiner.output_linear(torch.tanh(ep[t] + st["dproj"][0])).argmax(-1))
            if k == BLANK:
                break
            st["ctx"] = torch.cat([st["ctx"][:, 1:], torch.tensor([[k]], device=enc.device)], dim=1)
            st["dproj"] = m._dec_step(st["ctx"])
            frames.append(t)
    return None, np.array(frames, dtype=np.int64)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pool(lst):
    lst = [x for x in lst if x.get("tokens")]
    tokens = sum(x["tokens"] for x in lst)
    frames = sum(x["frames"] for x in lst)
    fw = sum(x["frames_with_token"] for x in lst)
    return {"clips": len(lst), "tokens_per_emitting_frame": round(tokens / max(1, fw), 3),
            "frames_with_token_pct": round(100 * fw / max(1, frames), 2),
            "burst_token_pct": round(100 * sum(x["burst_tokens"] for x in lst) / max(1, tokens), 2),
            "tokens_in_first_10pct_frames_pct": round(100 * sum(x["tokens_first_10pct"] for x in lst) / max(1, tokens), 2),
            "clips_with_frame_ge10_tokens": sum(1 for x in lst if x["max_tokens_one_frame"] >= 10)}


@torch.no_grad()
def analyse(m, tok, feat, dev):
    out = {"loss": {}, "burst": {}}
    for sname, stride in LOSS_SETS.items():
        ds = PackedAudio(PACKED, sname, max_seconds=20.0 if sname == "v3_gate_train" else None,
                         min_seconds=0.5 if sname == "v3_gate_train" else 0.0)
        acc = {}
        for i in range(0, len(ds), stride):
            wav, wl, tg, tl, items = collate(ds, [i], tok)
            if int(tl[0]) == 0:
                continue
            fl = feature_lengths(wl)
            r = m.loss(feat(wav.to(dev)), fl.to(dev), tg.to(dev), tl.to(dev), 1.0, 1.0)
            for key in (items[0]["language"], "all"):
                a = acc.setdefault(key, {"rnnt": 0.0, "ctc": 0.0, "tokens": 0, "clips": 0, "ctc_inf": 0})
                n = int(tl[0])
                a["rnnt"] += float(r["rnnt"]) * n
                c = float(r["ctc"])
                if c == 0.0:            # zero_infinity: infeasible CTC alignment, excluded from the mean
                    a["ctc_inf"] += 1
                else:
                    a["ctc"] += c * n
                a["tokens"] += n
                a["clips"] += 1
        out["loss"][sname] = {k: {"rnnt_per_token": round(v["rnnt"] / v["tokens"], 4),
                                  "ctc_per_token": round(v["ctc"] / max(1, v["tokens"]), 4),
                                  "clips": v["clips"], "ctc_infeasible_clips": v["ctc_inf"]} for k, v in acc.items()}
        print("  loss", sname, out["loss"][sname]["all"], flush=True)
    for sname, stride in BURST_SETS.items():
        ds = PackedAudio(PACKED, sname, max_seconds=20.0 if sname == "v3_gate_train" else None,
                         min_seconds=0.5 if sname == "v3_gate_train" else 0.0)
        ref_st, gr_st, absms = [], [], []
        for i in range(0, len(ds), stride):
            wav, wl, tg, tl, items = collate(ds, [i], tok)
            U = int(tl[0])
            if U == 0:
                continue
            enc, ol = m.encode(feat(wav.to(dev)), feature_lengths(wl).to(dev))
            T = int(ol[0])
            enc = enc[:1, :T]
            dec = m.decoder(torch.nn.functional.pad(tg[None].to(dev), (1, 0), value=BLANK))
            lp = m.joint_logits(enc, dec)[0].log_softmax(-1).cpu().numpy()
            rf = rnnt_viterbi(lp[:, :, BLANK], lp[:, np.arange(U), np.array(tg.tolist())])
            cf = ctc_viterbi(m.ctc_out(enc)[0].float().log_softmax(-1).cpu().numpy(), tg.tolist())
            _, gf = greedy_frames(m, enc[0])
            ref_st.append(frame_stats(rf, T))
            gr_st.append(frame_stats(gf, T))
            if cf is not None:
                absms += (np.abs(rf - cf) * FRAME_MS).tolist()
        a = np.array(absms) if absms else np.array([np.nan])
        out["burst"][sname] = {"rnnt_viterbi_of_reference": pool(ref_st), "greedy_max5": pool(gr_st),
                               "rnnt_vs_ctc_median_abs_ms": round(float(np.median(a)), 1),
                               "rnnt_vs_ctc_pct_within_200ms": round(100 * float(np.mean(a <= 200)), 2)}
        print("  burst", sname, out["burst"][sname]["rnnt_viterbi_of_reference"], flush=True)
    return out


def repetition(run, u):
    res = {}
    for hp in sorted((run / "hyps").glob(f"u{u:06d}_*.jsonl")):
        rows = [json.loads(line) for line in open(hp, encoding="utf-8")]
        st = [text_stats(r["ref"], r["hyp"]) for r in rows]
        n = max(1, len(rows))
        res[hp.stem.split("_", 1)[1]] = {
            "clips": len(rows), "empty_hyp_pct": round(100 * sum(1 for r in rows if not r["hyp"].strip()) / n, 2),
            "adjacent_repeated_word_errors": sum(s["adjacent_repeated_words"] for s in st),
            "clips_with_repeated_phrase_pct": round(100 * sum(s["repeated_phrase"] for s in st) / n, 2),
            "clips_looping_pct": round(100 * sum(s["looping"] for s in st) / n, 2),
            "clips_incomplete_pct": round(100 * sum(s["incomplete"] for s in st) / n, 2),
            "distinct_hyp_pct": round(100 * len({r["hyp"] for r in rows}) / n, 2)}
    return res


def main(run, smoke=None):
    """smoke = (checkpoint path, output json path): first clip per set only, for testing the script."""
    run = Path(run)
    out_path = run.parent / "checkpoint_analysis.json" if not smoke else Path(smoke[1])
    if smoke:
        for d in (LOSS_SETS, BURST_SETS):
            for k in d:
                d[k] = 10 ** 6
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(8)
    feat = LogMel(80).to(dev)
    res = {"created": time.strftime("%Y-%m-%d %H:%M"), "device": dev, "loss_sets_stride": LOSS_SETS,
           "burst_sets_stride": BURST_SETS, "checkpoints": {}}
    for ck_path in ([Path(smoke[0])] if smoke else sorted(run.glob("ckpt_u*.ckpt"))):
        h0 = sha(ck_path)
        ck = torch.load(ck_path, map_location="cpu")
        u = ck["state"]["update"]
        print(ck_path.name, "update", u, flush=True)
        tok = Tokenizer.load(run / "tokenizer.json")
        m = Zipformer2Transducer(80, ck["meta"]["vocab"], **ck["meta"]["preset"])
        m.load_state_dict(ck["model"])
        m.eval().to(dev)
        r = analyse(m, tok, feat, dev)
        r["repetition_on_trainer_hyps"] = repetition(run, u)
        r["sha256"] = h0
        r["checkpoint_unchanged"] = sha(ck_path) == h0
        res["checkpoints"][f"u{u:06d}"] = r
        out_path.with_suffix(".partial.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:4] if len(sys.argv) > 3 else None)
