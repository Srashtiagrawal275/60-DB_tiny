"""Root-cause audit, step 1 (read-only, 2026-12-08): mathematical correctness checks of the CURRENT code.

No parameter is trained, no data file is changed. Output: experiments/rootcause/math_checks.json
Checks (each PASS/FAIL with numbers):
  M1  LogMel frame count == feature_lengths() for many lengths
  M2  model.output_lengths() == actual encoder output length (unpadded clips)
  M3  batch-padding invariance: a clip's logits alone == its logits inside a padded batch (valid frames)
  M4  causality: perturbing features from frame F on leaves every encoder frame whose chunk ends before F unchanged
      (and does change the frames allowed to see F -> the mask is not over-blocking)
  M5  streaming forward_chunk == offline encode
  M6  CTC: F.ctc_loss == brute-force path enumeration on a hand example (blank 0, (T,B,V) layout, repeats)
  M7  model.loss() == per-clip F.ctc_loss on (T,B,V) log-softmax over the vocab dim; blank id 0 == tokenizer blank
  M8  greedy decoder on a hand example
  M9  tokenizer round trip on every training transcript; <unk> count; blank never produced by encode
  M10 CTC feasibility incl. adjacent repeats on the E5/E6 training pool (what the trainer's filter misses)
  M11 every encoder/CTC parameter receives a finite, non-zero gradient (one tiny fp32 batch)
Usage: python scripts/rc_math_checks.py <ckpt_path>
"""
import itertools
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402
from src.decoding.ctc import greedy_ids  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

OUT = ROOT / "experiments/rootcause"
R = {}


def rec(name, ok, **kw):
    R[name] = {"result": "PASS" if ok else "FAIL", **kw}
    print(name, R[name], flush=True)


def brute_ctc(logp, target, blank=0):
    """-log sum over all frame paths that collapse to target. logp (T,V)."""
    T, V = logp.shape
    tot = []
    for path in itertools.product(range(V), repeat=T):
        seq, prev = [], None
        for p in path:
            if p != prev and p != blank:
                seq.append(p)
            prev = p
        if seq == list(target):
            tot.append(sum(float(logp[t, p]) for t, p in enumerate(path)))
    return -torch.logsumexp(torch.tensor(tot, dtype=torch.float64), 0).item() if tot else math.inf


def main():
    ck_path = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dcfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    packed = Path(dcfg["data_root"]) / "packed"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    tok = Tokenizer.load(ck_path.parent / "tokenizer.json")
    model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
    model.load_state_dict(ck["model"])
    model.eval()
    feat = LogMel(ck["n_mels"])
    R["ckpt"] = str(ck_path)

    # M1
    bad = [n for n in list(range(0, 2000, 7)) + [16000, 16001, 48123, 320000]
           if feat(torch.zeros(1, n)).size(1) != int(feature_lengths(torch.tensor([n]))[0])]
    rec("M1_feature_lengths", not bad, mismatches=bad[:10])

    val = PackedAudio(packed, "v1_val_clean")
    idx = [i for i in range(len(val)) if 2 <= val.seconds(i) <= 9][:: 50][:8]
    # M2
    mism = []
    with torch.no_grad():
        for i in idx:
            w = torch.from_numpy(val.wav(i))[None]
            f = feat(w)
            enc, ol = model.encode(f, torch.tensor([f.size(1)]))
            if enc.size(1) != int(ol[0]):
                mism.append((i, enc.size(1), int(ol[0])))
    rec("M2_output_lengths", not mism, clips=len(idx), mismatches=mism)

    # M3
    with torch.no_grad():
        wav, wl, _, _, _ = collate(val, idx, tok)
        fb = feat(wav)
        flb = feature_lengths(wl)
        lb, olb = model(fb, flb)
        md = 0.0
        for k, i in enumerate(idx):
            w = torch.from_numpy(val.wav(i))[None]
            f = feat(w)
            l1, ol1 = model(f, torch.tensor([f.size(1)]))
            n = int(ol1[0])
            md = max(md, float((l1[0, :n] - lb[k, :n]).abs().max()))
    rec("M3_padding_invariance", md < 1e-3, max_abs_logit_diff=md)

    # M4 causality (receptive field of encoder frame j: feature frames <= 4j; chunk c sees up to 4*(8c+7))
    with torch.no_grad():
        w = torch.from_numpy(val.wav(idx[3]))[None]
        f = feat(w)
        T = f.size(1)
        e0, ol = model.encode(f, torch.tensor([T]))
        res = []
        for Fp in [200, 333, 500]:
            f2 = f.clone()
            f2[:, Fp:] += torch.randn_like(f2[:, Fp:]) * 3.0
            e1, _ = model.encode(f2, torch.tensor([T]))
            d = (e1 - e0).abs().amax(-1)[0]
            ch = model.chunk
            last_feat = torch.tensor([4 * (ch * (j // ch) + ch - 1) for j in range(e0.size(1))])
            must_same = last_feat < Fp
            res.append({"perturb_from_feature_frame": Fp,
                        "max_change_frames_that_must_not_see_it": float(d[must_same].max()) if must_same.any() else 0.0,
                        "min_change_frames_that_see_it": float(d[~must_same].min()) if (~must_same).any() else None,
                        "first_changed_encoder_frame": int((d > 1e-5).nonzero()[0]) if (d > 1e-5).any() else None,
                        "first_frame_allowed_to_see_it": int((~must_same).nonzero()[0])})
    ok = all(r["max_change_frames_that_must_not_see_it"] < 1e-5 for r in res)
    rec("M4_causality_chunk_mask", ok, chunk_frames=model.chunk, left_chunks=model.blocks[0].att.left // model.chunk,
        cases=res)

    # M5 streaming == offline
    with torch.no_grad():
        step = model.chunk * model.total_stride
        n = (T // step) * step
        e_off, _ = model.encode(f[:, :n], torch.tensor([n]))
        st, outs = None, []
        for s in range(0, n, step):
            o, st = model.forward_chunk(f[:, s:s + step], st)
            outs.append(o)
        e_str = torch.cat(outs, 1)
        d = float((e_off - e_str).abs().max())
    rec("M5_streaming_equals_offline", d < 1e-3, max_abs_diff=d, frames=e_off.size(1))

    # M6 CTC hand example: T=4, V=3 (0 blank), targets [1,2] and [1,1] (repeat needs a blank between)
    torch.manual_seed(1)
    lp = torch.randn(4, 3, dtype=torch.float64).log_softmax(-1)
    cases = []
    for tg in ([1, 2], [1, 1], [2]):
        ref = brute_ctc(lp, tg)
        got = float(F.ctc_loss(lp[:, None, :], torch.tensor([tg]), torch.tensor([4]), torch.tensor([len(tg)]),
                               blank=0, reduction="sum"))
        cases.append({"target": tg, "brute_force": round(ref, 6), "F.ctc_loss": round(got, 6)})
    lp3 = torch.randn(3, 3, dtype=torch.float64).log_softmax(-1)   # [1,1,1] needs 5 frames -> infeasible in 3
    inf = float(F.ctc_loss(lp3[:, None, :], torch.tensor([[1, 1, 1]]), torch.tensor([3]), torch.tensor([3]),
                           blank=0, reduction="sum"))
    ok = all(abs(c["brute_force"] - c["F.ctc_loss"]) < 1e-6 for c in cases) and math.isinf(inf)
    rec("M6_ctc_vs_bruteforce", ok, cases=cases, infeasible_repeat_case_loss=inf)

    # M7 model.loss == manual per-clip CTC
    with torch.no_grad():
        wav, wl, tg, tl, _ = collate(val, idx[:4], tok)
        fb, flb = feat(wav), feature_lengths(wl)
        got = float(model.loss(fb, flb, tg, tl, rnnt_weight=0.0, ctc_weight=1.0)["ctc"])
        logits, ol = model(fb, flb)
        man, off = 0.0, 0
        for b in range(4):
            t = tg[off: off + int(tl[b])]
            off += int(tl[b])
            lpb = logits[b, : int(ol[b])].float().log_softmax(-1)
            man += float(F.ctc_loss(lpb[:, None, :], t[None], ol[b: b + 1], tl[b: b + 1], blank=0, reduction="sum"))
        man /= float(tl.sum())
    rec("M7_model_loss_layout", abs(got - man) < 1e-3 and tok.blank_id == 0 and tok.itos[0] == "<blank>",
        model_loss=round(got, 5), manual=round(man, 5), tokenizer_blank=tok.itos[0], vocab=len(tok))

    # M8 greedy decoder
    lg = torch.full((1, 8, 4), -9.0)
    for t, k in enumerate([0, 1, 1, 0, 1, 2, 2, 3]):
        lg[0, t, k] = 0.0
    g = greedy_ids(lg, torch.tensor([8]))[0]
    rec("M8_greedy_decoder", g == [1, 1, 2, 3], frames=[0, 1, 1, 0, 1, 2, 2, 3], decoded=g, expected=[1, 1, 2, 3])

    # M9 tokenizer round trip on the whole training pool + M10 feasibility with repeats
    pool = PackedAudio(packed, "v1_clean_pool", max_seconds=20, min_seconds=0.5)
    rt_bad, unk, blank_tok, inf_rep, inf_plain, tight = 0, 0, 0, 0, 0, 0
    by_src = {}
    for it in pool.items:
        ids = tok.encode(it["text"])
        rt_bad += tok.decode(ids) != it["text"]
        unk += ids.count(1)
        blank_tok += ids.count(0)
        o = int(model.output_lengths(feature_lengths(torch.tensor([it["n"]])))[0])
        rep = sum(a == b for a, b in zip(ids, ids[1:]))
        if len(ids) > o:
            inf_plain += 1
        elif len(ids) + rep > o:
            inf_rep += 1
            by_src[it["source"]] = by_src.get(it["source"], 0) + 1
        if len(ids) + rep > 0.77 * o:
            tight += 1
    rec("M9_tokenizer_roundtrip", rt_bad == 0 and blank_tok == 0, clips=len(pool.items), roundtrip_mismatch=rt_bad,
        unk_tokens=unk, blank_ids_in_targets=blank_tok)
    rec("M10_ctc_feasibility_with_repeats", True, note="informational; zero_infinity=True zeroes these losses",
        infeasible_filtered_by_trainer=inf_plain, infeasible_only_due_to_repeats_kept_in_training=inf_rep,
        by_source=by_src, clips_needing_over_77pct_of_frames=tight)

    # M11 gradient reaches every parameter
    model.train()
    torch.manual_seed(0)
    wav, wl, tg, tl, _ = collate(val, idx[:4], tok)
    loss = model.loss(feat(wav), feature_lengths(wl), tg, tl, rnnt_weight=0.0, ctc_weight=1.0)["total"]
    loss.backward()
    zero, nonfin, none = [], [], []
    rnnt = ("embed.", "pred.", "joint_")
    for n, p in model.named_parameters():
        if n.startswith(rnnt):
            continue
        if p.grad is None:
            none.append(n)
        elif not torch.isfinite(p.grad).all():
            nonfin.append(n)
        elif float(p.grad.abs().max()) == 0.0:
            zero.append(n)
    rec("M11_gradient_reaches_all_params", not (zero or nonfin or none), no_grad=none, zero_grad=zero,
        nonfinite=nonfin, note="RNN-T head excluded (rnnt_weight 0 in E2-E6)")

    (OUT / "math_checks.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
