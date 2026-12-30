"""Model 1 (archfit_20261214_r1 / C2_zf2_bpe1024) decoding experiment: greedy vs RNN-T beam search 4 / 8 / 16.

Evaluation only: no training, checkpoint read-only (sha256 recorded before and after), CPU only (the GPU is in use by
the fit test). Same 664 clips (arch_fit_v1) the fit test evaluates on. Each clip is encoded ONCE, batch size 1, and
every decoder runs on the same encoder output, so decoder differences are the only differences.

Beam search = icefall `modified_beam_search` (egs/librispeech/ASR/zipformer/beam_search.py), batch size 1:
  * a hypothesis = token sequence (starting from the training start context [-1, blank]) + log-probability;
  * per encoder frame, every hypothesis is extended by every token (blank keeps the sequence, a non-blank appends it);
    scores = hyp log-prob + log_softmax(joiner(enc[t], predictor(last 2 tokens of that hyp)));
  * the top `beam` (hypothesis, token) pairs over all hypotheses are kept; identical sequences are merged by log-add;
  * at most ONE non-blank token per frame (icefall's restriction for this search);
  * final answer = highest log-prob / length (icefall `get_most_probable(length_norm=True)`).
Predictor state is exact: the stateless predictor's state IS the last 2 tokens of each hypothesis.

    python scripts/model1_beam_search_eval.py
"""
import hashlib
import json
import math
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, collate, feature_lengths  # noqa: E402
from src.evaluation.metrics import cer, wer  # noqa: E402
from src.models.zipformer2.asr_model import BLANK, Zipformer2Transducer  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

RUN = ROOT / "experiments/arch_redesign/archfit_20261214_r1/C2_zf2_bpe1024"
CKPT = RUN / "best.ckpt"
OUT = ROOT / "experiments/arch_redesign/archfit_20261214_r1/beam_eval_model1"
BEAMS = (4, 8, 16)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.no_grad()
def modified_beam_search(m, enc, beam):
    """enc (T, D) for one clip -> token list (no start context)."""
    ctx = m.context_size
    start = (-1,) * (ctx - 1) + (BLANK,)
    hyps = {start: 0.0}
    ep = m.joiner.encoder_proj(enc)                        # (T, J)
    cache = {}
    for t in range(enc.size(0)):
        keys = list(hyps)
        need = [k for k in keys if k[-ctx:] not in cache]
        if need:
            c = torch.tensor([list(k[-ctx:]) for k in need], dtype=torch.long)
            dp = m.joiner.decoder_proj(m.decoder(c, need_pad=False)[:, 0])
            for k, v in zip(need, dp):
                cache[k[-ctx:]] = v
        dproj = torch.stack([cache[k[-ctx:]] for k in keys])                       # (H, J)
        logp = m.joiner.output_linear(torch.tanh(ep[t][None] + dproj)).log_softmax(-1)  # (H, V)
        tot = logp + torch.tensor([hyps[k] for k in keys])[:, None]
        V = tot.size(1)
        top = torch.topk(tot.flatten(), min(beam, tot.numel()))
        new = {}
        for s, idx in zip(top.values.tolist(), top.indices.tolist()):
            h, tok = divmod(idx, V)
            ys = keys[h] if tok == BLANK else keys[h] + (tok,)
            new[ys] = s if ys not in new else float(torch.logaddexp(torch.tensor(new[ys]), torch.tensor(s)))
        hyps = new
    best = max(hyps, key=lambda k: hyps[k] / max(1, len(k)))
    return list(best[ctx:])


@torch.no_grad()
def standard_beam_search(m, enc, beam, max_pops_per_frame=400):
    """icefall `beam_search` (Graves 2012, Algorithm 1 as simplified in icefall), batch size 1:
    several non-blank tokens may be emitted in one frame. Per frame: A = hypotheses carried in, B = empty;
    repeatedly pop the most probable y* from A, score joiner(enc[t], predictor(y*)); y*+blank goes to B,
    y*+k (top beam+1 non-blank k) go back to A (identical sequences merged by log-add in both lists); stop when
    B holds >= beam hypotheses more probable than the best in A, then keep B's top beam and move to t+1.
    Safety cap (not in icefall): at most `max_pops_per_frame` pops per frame (counted in the results)."""
    ctx = m.context_size
    start = (-1,) * (ctx - 1) + (BLANK,)
    ep = m.joiner.encoder_proj(enc)
    cache = {}

    def add(d, ys, lp):
        d[ys] = lp if ys not in d else math.log(math.exp(d[ys] - max(d[ys], lp)) + math.exp(lp - max(d[ys], lp))) + max(d[ys], lp)

    Bh = {start: 0.0}
    capped = 0
    for t in range(enc.size(0)):
        A, Bh = Bh, {}
        pops = 0
        while A:
            ys = max(A, key=A.get)
            lp0 = A.pop(ys)
            k = ys[-ctx:]
            if k not in cache:
                cache[k] = m.joiner.decoder_proj(m.decoder(torch.tensor([list(k)]), need_pad=False)[:, 0])[0]
            logp = m.joiner.output_linear(torch.tanh(ep[t] + cache[k])).log_softmax(-1)
            add(Bh, ys, lp0 + float(logp[BLANK]))
            vals, idx = logp.topk(beam + 1)
            for v, i in zip(vals.tolist(), idx.tolist()):
                if i != BLANK:
                    add(A, ys + (i,), lp0 + v)
            pops += 1
            best_a = max(A.values()) if A else -float("inf")
            if sum(1 for v in Bh.values() if v > best_a) >= beam:
                break
            if pops >= max_pops_per_frame:
                capped += 1
                break
        Bh = dict(sorted(Bh.items(), key=lambda kv: -kv[1])[:beam])
    best = max(Bh, key=lambda k: Bh[k] / max(1, len(k)))
    return list(best[ctx:]), capped


def text_stats(ref, hyp):
    rw, hw = ref.split(), hyp.split()
    adj_rep = sum(1 for a, b in zip(hw, hw[1:]) if a == b) - sum(1 for a, b in zip(rw, rw[1:]) if a == b)
    # repeated phrase: an n-gram (n=2..4) immediately repeated in the hypothesis but not in the reference
    def rep_phrase(ws):
        for n in (2, 3, 4):
            for i in range(len(ws) - 2 * n + 1):
                if ws[i:i + n] == ws[i + n:i + 2 * n]:
                    return True
        return False
    looping = (rep_phrase(hw) and not rep_phrase(rw)) or bool(re.search(r"(.)\1{4,}", hyp)) or \
        len(hyp) > 1.5 * len(ref) + 5
    incomplete = len(hyp.strip()) < 0.6 * len(ref.strip())
    return {"adjacent_repeated_words": max(0, adj_rep), "repeated_phrase": rep_phrase(hw) and not rep_phrase(rw),
            "looping": looping, "incomplete": incomplete}


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    h0 = sha(CKPT)
    ck = torch.load(CKPT, map_location="cpu")
    tok = Tokenizer.load(RUN / "tokenizer.json")
    m = Zipformer2Transducer(80, ck["meta"]["vocab"], **ck["meta"]["preset"])
    m.load_state_dict(ck["model"])
    m.eval()
    ds = PackedAudio(Path("D:/STT-60db-data/packed"), "arch_fit_v1")
    feat = LogMel(80)
    names = (["greedy_max5_official", "greedy_max30"] + [f"modbeam{b}_max1perframe" for b in BEAMS]
             + [f"beam{b}_multi" for b in BEAMS])
    capped = defaultdict(int)
    rows, times, enc_time = [], defaultdict(float), 0.0
    t_all = time.time()
    for i in range(len(ds)):
        wav, wl, _, _, items = collate(ds, [i], tok)
        t0 = time.perf_counter()
        with torch.no_grad():
            enc, ol = m.encode(feat(wav), feature_lengths(wl))
        enc_time += time.perf_counter() - t0
        e = enc[0, :int(ol[0])]
        row = {"id": items[0]["id"], "lang": items[0]["language"], "ref": items[0]["text"]}
        for name, ms in (("greedy_max5_official", 5), ("greedy_max30", 30)):
            t0 = time.perf_counter()
            st = m.init_decoder_state(1, "cpu")
            g = m._greedy_frames(e[None], torch.tensor([e.size(0)]), st, ms)["hyps"][0]
            times[name] += time.perf_counter() - t0
            row[name] = tok.decode(g)
        for b in BEAMS:
            t0 = time.perf_counter()
            row[f"modbeam{b}_max1perframe"] = tok.decode(modified_beam_search(m, e, b))
            times[f"modbeam{b}_max1perframe"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            y, c = standard_beam_search(m, e, b)
            row[f"beam{b}_multi"] = tok.decode(y)
            capped[f"beam{b}_multi"] += c
            times[f"beam{b}_multi"] += time.perf_counter() - t0
        rows.append(row)
        if i % 50 == 0:
            print(i, round(time.time() - t_all), "s", flush=True)
    n = len(rows)
    res = {"checkpoint": str(CKPT.relative_to(ROOT)), "checkpoint_sha256_before": h0,
           "checkpoint_update": ck["state"]["update"], "clips": n, "device": "cpu (4 threads)",
           "encoder_seconds_total": round(enc_time, 1), "decoders": {}}
    for d in names:
        r = {"overall": {"cer": round(cer([x["ref"] for x in rows], [x[d] for x in rows]), 4),
                         "wer": round(wer([x["ref"] for x in rows], [x[d] for x in rows]), 4)}}
        for L in ("hi", "en", "hi-en"):
            s = [x for x in rows if x["lang"] == L]
            r[L] = {"clips": len(s), "cer": round(cer([x["ref"] for x in s], [x[d] for x in s]), 4),
                    "wer": round(wer([x["ref"] for x in s], [x[d] for x in s]), 4)}
        st = [text_stats(x["ref"], x[d]) for x in rows]
        r["exact_match_clips"] = sum(1 for x in rows if x[d] == x["ref"])
        r["adjacent_repeated_word_errors"] = sum(s["adjacent_repeated_words"] for s in st)
        r["clips_with_repeated_phrase"] = sum(s["repeated_phrase"] for s in st)
        r["clips_looping"] = sum(s["looping"] for s in st)
        r["clips_incomplete"] = sum(s["incomplete"] for s in st)
        r["frames_hitting_pop_cap"] = capped.get(d, 0)
        r["decode_seconds_total"] = round(times[d], 1)
        r["decode_ms_per_clip"] = round(1000 * times[d] / n, 1)
        res["decoders"][d] = r
    res["total_eval_seconds"] = round(time.time() - t_all, 1)
    res["checkpoint_sha256_after"] = sha(CKPT)
    res["checkpoint_unchanged"] = res["checkpoint_sha256_after"] == h0
    with open(OUT / "per_clip.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            x = dict(x)
            for d in names:
                x[f"{d}_cer"] = round(cer([x["ref"]], [x[d]]), 4)
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
