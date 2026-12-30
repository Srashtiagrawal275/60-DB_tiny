"""Read-only RNN-T alignment diagnostic: Model 2 (C1, letters) vs Model 1 (C2, BPE-1024), fit test archfit_20261214_r1.

Question: does each RNN-T head emit tokens where the audio is (about one token per 1-2 frames for letters), or does it
"recite", emitting most of the sentence in bursts inside a few frames? Model 1 was seen bursting in a 21-clip
spot check (docs/MODEL1_BEAM_SEARCH_EVALUATION.md). This script measures both models the same way on every clip.

Per clip, both models, final checkpoint (u3000; last.ckpt == best.ckpt for both, verified):
  1. RNN-T Viterbi alignment of the REFERENCE: the single most probable path through the full (T x U+1) lattice,
     using the model's own joiner. For each reference token, the encoder frame where it is emitted.
  2. CTC Viterbi forced alignment of the same reference with the SAME encoder's CTC head. This gives a second,
     independent per-token timeline. Its frame is the first frame of each token's segment.
  3. Greedy RNN-T decoding (max 5 symbols per frame, the official decoder): the frame of each emitted token.
  4. Speech span from the waveform: encoder-rate (40 ms) frames whose energy is within 40 dB of the clip's peak.
     This is a crude audio anchor that does not depend on any model.
Metrics (per clip, then pooled): frames with >= 1 token, max tokens in one frame, share of tokens emitted in a frame
holding >= 3 tokens ("burst share"), share emitted in the first 10% of frames, |RNN-T frame - CTC frame| in ms, and
the share of RNN-T emissions inside the speech span.

Strictly read-only: checkpoints are loaded with torch.load and never written; sha256 before and after is recorded.
No training, no change to datasets or configs. CPU only. Refuses to overwrite its output directory.

    python scripts/rnnt_alignment_diag.py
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
warnings.filterwarnings("ignore")

from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402
from src.models.zipformer2.asr_model import BLANK, Zipformer2Transducer  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

EXP = ROOT / "experiments/arch_redesign/archfit_20261214_r1"
MODELS = {"model2_C1_letters": EXP / "C1_zf2_cp", "model1_C2_bpe1024": EXP / "C2_zf2_bpe1024"}
CKPT_NAME = "last.ckpt"
OUT = EXP / "alignment_diag"
PACKED = Path("D:/STT-60db-data/packed")
# trained clips (all 664) + unseen speakers (every 8th Vaani eval clip, fixed stride, ~279 clips)
SETS = {"arch_fit_v1": 1, "v3_eval_vaani": 8}
FRAME_MS = 40.0
BURST = 3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rnnt_viterbi(blank_lp, tok_lp):
    """blank_lp (T, U+1), tok_lp (T, U) log-probs -> emission frame per token (U,), or None if U == 0."""
    T, U1 = blank_lp.shape
    U = U1 - 1
    NEG = -1e30
    alpha = np.full((T, U1), NEG)
    back = np.zeros((T, U1), dtype=np.int8)          # 0 = came by blank from (t-1,u), 1 = by token from (t,u-1)
    for t in range(T):
        if t == 0:
            row = np.full(U1, NEG)
            row[0] = 0.0
        else:
            row = alpha[t - 1] + blank_lp[t - 1]
        b = np.zeros(U1, dtype=np.int8)
        r = row.tolist()
        tl = tok_lp[t].tolist()
        for u in range(1, U1):
            v = r[u - 1] + tl[u - 1]
            if v > r[u]:
                r[u] = v
                b[u] = 1
        alpha[t] = r
        back[t] = b
    # path ends with the final blank at (T-1, U)
    frames = []
    t, u = T - 1, U
    while u > 0 or t > 0:
        if u > 0 and back[t, u] == 1:
            frames.append(t)
            u -= 1
        else:
            t -= 1
    frames.reverse()
    return np.array(frames)


def ctc_viterbi(lp, tgt):
    """lp (T, V) CTC log-probs, tgt list of ids -> first frame of each token's segment (U,), or None if infeasible."""
    T = lp.shape[0]
    ext = [BLANK]
    for x in tgt:
        ext += [x, BLANK]
    S = len(ext)
    ext = np.array(ext)
    NEG = -1e30
    emit = lp[:, ext]                                   # (T, S)
    skip_ok = np.zeros(S, dtype=bool)
    for s in range(2, S):
        skip_ok[s] = ext[s] != BLANK and ext[s] != ext[s - 2]
    alpha = np.full(S, NEG)
    alpha[0] = emit[0, 0]
    if S > 1:
        alpha[1] = emit[0, 1]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        a0 = alpha
        a1 = np.concatenate([[NEG], alpha[:-1]])
        a2 = np.where(skip_ok, np.concatenate([[NEG, NEG], alpha[:-2]]), NEG)
        stack = np.stack([a0, a1, a2])
        k = stack.argmax(0)
        alpha = stack.max(0) + emit[t]
        back[t] = k
    s = S - 1 if S == 1 or alpha[S - 1] >= alpha[S - 2] else S - 2
    if alpha[s] < -1e29:
        return None
    states = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= back[t, s]
    first = {}
    for t, st in enumerate(states):
        if st % 2 == 1 and st not in first:
            first[st] = t
    return np.array([first[2 * i + 1] for i in range(len(tgt))])


@torch.no_grad()
def greedy_frames(m, enc, max_symbols=5):
    """batch 1 greedy RNN-T (same rule as Zipformer2Transducer._greedy_frames) -> (tokens, frame of each token)."""
    st = m.init_decoder_state(1, "cpu")
    ep = m.joiner.encoder_proj(enc)
    toks, frames = [], []
    for t in range(enc.size(0)):
        for _ in range(max_symbols):
            k = int(m.joiner.output_linear(torch.tanh(ep[t] + st["dproj"][0])).argmax(-1))
            if k == BLANK:
                break
            st["ctx"] = torch.cat([st["ctx"][:, 1:], torch.tensor([[k]])], dim=1)
            st["dproj"] = m._dec_step(st["ctx"])
            toks.append(k)
            frames.append(t)
    return toks, np.array(frames)


def speech_span(wav, T):
    """crude energy-based speech span in encoder frames (40 ms = 640 samples)."""
    w = wav.numpy()
    hop = 640
    n = max(1, min(T, len(w) // hop))
    e = np.array([float(np.mean(w[i * hop:(i + 1) * hop] ** 2)) + 1e-12 for i in range(n)])
    db = 10 * np.log10(e)
    act = np.nonzero(db > db.max() - 40.0)[0]
    return int(act[0]), int(act[-1])


def frame_stats(frames, T):
    if len(frames) == 0:
        return {"tokens": 0}
    cnt = np.bincount(frames, minlength=T)
    in_burst = int(cnt[cnt >= BURST].sum())
    return {"tokens": int(len(frames)), "frames": int(T), "frames_with_token": int((cnt > 0).sum()),
            "max_tokens_one_frame": int(cnt.max()), "burst_tokens": in_burst,
            "tokens_first_10pct": int((frames < max(1, round(0.1 * T))).sum()),
            "first_frame": int(frames.min()), "last_frame": int(frames.max())}


@torch.no_grad()
def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    feat = LogMel(80)
    res = {"created": time.strftime("%Y-%m-%d %H:%M"), "checkpoint": CKPT_NAME, "burst_threshold": BURST,
           "sets": {k: f"every {v} clip(s)" for k, v in SETS.items()}, "models": {}}
    t_all = time.time()
    with open(OUT / "per_clip.jsonl", "w", encoding="utf-8") as fo:
        for mname, run in MODELS.items():
            ck_path = run / CKPT_NAME
            h0 = sha(ck_path)
            ck = torch.load(ck_path, map_location="cpu")
            tok = Tokenizer.load(run / "tokenizer.json")
            m = Zipformer2Transducer(80, ck["meta"]["vocab"], **ck["meta"]["preset"])
            m.load_state_dict(ck["model"])
            m.eval()
            mres = {"checkpoint_update": ck["state"]["update"], "sha256_before": h0, "sets": {}}
            for sname, stride in SETS.items():
                ds = PackedAudio(PACKED, sname)
                pooled = {k: [] for k in ("rnnt", "greedy")}
                agg = {"clips": 0, "skipped_empty_target": 0, "ctc_infeasible": 0, "rnnt_ctc_abs_ms": [],
                       "rnnt_minus_ctc_ms": [], "rnnt_in_speech": 0, "rnnt_tokens": 0, "ctc_in_speech": 0,
                       "ctc_tokens": 0, "clip_rnnt_frac_frames_with_token": [], "clip_max_tokens_one_frame": []}
                for i in range(0, len(ds), stride):
                    wav, wl, tg, tl, items = collate(ds, [i], tok)
                    U = int(tl[0])
                    if U == 0:
                        agg["skipped_empty_target"] += 1
                        continue
                    enc, ol = m.encode(feat(wav), feature_lengths(wl))
                    T = int(ol[0])
                    enc = enc[:1, :T]
                    tgt = tg.tolist()
                    dec = m.decoder(torch.nn.functional.pad(tg[None], (1, 0), value=BLANK))
                    lp = m.joint_logits(enc, dec)[0].log_softmax(-1).numpy()        # (T, U+1, V)
                    blank_lp = lp[:, :, BLANK]
                    tok_lp = lp[:, np.arange(U), np.array(tgt)]                      # (T, U)
                    rf = rnnt_viterbi(blank_lp, tok_lp)
                    clp = m.ctc_out(enc)[0].float().log_softmax(-1).numpy()
                    cf = ctc_viterbi(clp, tgt)
                    gt, gf = greedy_frames(m, enc[0])
                    s0, s1 = speech_span(wav[0, :int(wl[0])], T)
                    rs, gs = frame_stats(rf, T), frame_stats(gf, T)
                    pooled["rnnt"].append(rs)
                    pooled["greedy"].append(gs)
                    agg["clips"] += 1
                    agg["clip_rnnt_frac_frames_with_token"].append(rs["frames_with_token"] / T)
                    agg["clip_max_tokens_one_frame"].append(rs["max_tokens_one_frame"])
                    in_sp = int(((rf >= s0 - 3) & (rf <= s1 + 3)).sum())
                    agg["rnnt_in_speech"] += in_sp
                    agg["rnnt_tokens"] += U
                    row = {"model": mname, "set": sname, "id": items[0]["id"], "lang": items[0]["language"],
                           "T": T, "U": U, "speech_span": [s0, s1], "rnnt_frames": rf.tolist(),
                           "greedy_frames": gf.tolist(), "greedy_text": tok.decode(gt), "ref": items[0]["text"]}
                    if cf is None:
                        agg["ctc_infeasible"] += 1
                    else:
                        d = (rf - cf) * FRAME_MS
                        agg["rnnt_ctc_abs_ms"] += np.abs(d).tolist()
                        agg["rnnt_minus_ctc_ms"] += d.tolist()
                        agg["ctc_in_speech"] += int(((cf >= s0 - 3) & (cf <= s1 + 3)).sum())
                        agg["ctc_tokens"] += U
                        row["ctc_frames"] = cf.tolist()
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(mname, sname, agg["clips"], "clips", round(time.time() - t_all), "s", flush=True)

                def pool(lst):
                    lst = [x for x in lst if x.get("tokens")]
                    tokens = sum(x["tokens"] for x in lst)
                    frames = sum(x["frames"] for x in lst)
                    return {"clips_with_tokens": len(lst), "tokens": tokens, "frames": frames,
                            "tokens_per_frame": round(tokens / max(1, frames), 4),
                            "frames_with_token_pct": round(100 * sum(x["frames_with_token"] for x in lst) / max(1, frames), 2),
                            "tokens_per_emitting_frame": round(tokens / max(1, sum(x["frames_with_token"] for x in lst)), 3),
                            "burst_token_pct": round(100 * sum(x["burst_tokens"] for x in lst) / max(1, tokens), 2),
                            "tokens_in_first_10pct_frames_pct": round(100 * sum(x["tokens_first_10pct"] for x in lst) / max(1, tokens), 2),
                            "max_tokens_one_frame_median_clip": float(np.median([x["max_tokens_one_frame"] for x in lst])) if lst else None,
                            "max_tokens_one_frame_max": max([x["max_tokens_one_frame"] for x in lst], default=None),
                            "clips_with_frame_ge10_tokens": sum(1 for x in lst if x["max_tokens_one_frame"] >= 10)}
                a = np.array(agg["rnnt_ctc_abs_ms"]) if agg["rnnt_ctc_abs_ms"] else np.array([np.nan])
                sgn = np.array(agg["rnnt_minus_ctc_ms"]) if agg["rnnt_minus_ctc_ms"] else np.array([np.nan])
                mres["sets"][sname] = {
                    "clips": agg["clips"], "skipped_empty_target": agg["skipped_empty_target"],
                    "ctc_infeasible_clips": agg["ctc_infeasible"],
                    "rnnt_viterbi_of_reference": pool(pooled["rnnt"]),
                    "greedy_decoding_max5": pool(pooled["greedy"]),
                    "rnnt_vs_ctc_token_time": {"median_abs_ms": round(float(np.median(a)), 1),
                                               "mean_abs_ms": round(float(np.mean(a)), 1),
                                               "pct_within_200ms": round(100 * float(np.mean(a <= 200)), 2),
                                               "median_signed_ms_rnnt_minus_ctc": round(float(np.median(sgn)), 1)},
                    "rnnt_tokens_in_speech_span_pct": round(100 * agg["rnnt_in_speech"] / max(1, agg["rnnt_tokens"]), 2),
                    "ctc_tokens_in_speech_span_pct": round(100 * agg["ctc_in_speech"] / max(1, agg["ctc_tokens"]), 2),
                    "clip_frac_frames_with_token_median": round(float(np.median(agg["clip_rnnt_frac_frames_with_token"])), 4),
                }
            mres["sha256_after"] = sha(ck_path)
            mres["checkpoint_unchanged"] = mres["sha256_after"] == h0
            res["models"][mname] = mres
    res["total_seconds"] = round(time.time() - t_all, 1)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
