"""D6-CV evaluation on the COMPLETE Svarah test set - READ-ONLY (owner 2026-12-09; run only after D6 is trained).

Svarah rules: never trained on, never used for checkpoint selection or early stopping, never modified.
  * audio is opened through PackedAudio (numpy.memmap mode "r"); no file under packed/ is written
  * sha256 of every Svarah file used is recorded before and verified after; any change -> error
  * models run in eval mode under torch.no_grad(); no optimizer, no checkpoint is written
  * the script refuses to score a checkpoint whose own config trains on a Svarah set
  * checkpoints are fixed in advance (same updates for D6 and D4: 1000, 2000, 3000; decision at 3000), never
    chosen by Svarah results

Scored sets (all clips, no sampling):
  v1_test_svarah     (source en_svarah)       PRIMARY
  v1_cv27_india_dev  (CV, speaker-disjoint)   monitoring (only if packed; never used for selection)
  v1_val_clean       (NPTEL en / hi / hi-en)  secondary: no-regression + listening per language
Per set x language: greedy CER and WER, character / word accuracy (= 100*(1-CER|WER), floored at 0; owner
2026-12-09: accuracy is REPORTED for every set, D6 vs D4, but is not part of the pass rule), % hypotheses mostly Latin, Latin share of letter probability on speech /
non-speech frames, own-transcript-vs-other win rate (partner = next clip by length, same set+language), reversal
penalty (own-transcript CTC loss on time-reversed audio minus normal, nats/token). Methods = scripts/rc_d7_english_sources.py.

Pre-registered criteria (docs/D6_DESIGN_DRAFT.md §4), at the chosen update (default 3000):
  PRIMARY PASS  : D6 on Svarah: Latin share on speech frames >= 80 % AND hypotheses mostly Latin >= 80 %
                  (D4 reference, 400-clip D7 sample: 4.1 % / 2.0 %)
  SECONDARY     : D6 Svarah own>other >= 60 % and reversal penalty >= 0.2; Svarah CER reported vs D4
                  NPTEL en (v1_val_clean): D6 CER <= D4 CER + 0.02
                  hi and hi-en (v1_val_clean): own>other within 5 points of D4 and reversal penalty within 0.1 of D4
HINDI RETENTION GATE (owner 2026-12-09; REQUIRED for D6 success): v1_val_clean Hindi (all 675 Kathbath clips),
  D6 vs D4 at the same update:  own>other >= 75 % AND >= D4 - 5 pts;  reversal penalty >= 0.5 AND >= D4 - 0.1;
  CER <= D4 + 0.02 (char/word accuracy reported);  Devanagari share on Hindi speech frames >= 90 %.
  Hinglish: same comparisons, report only.
TRAJECTORY (owner 2026-12-09): everything is scored at u1000, u2000, u3000 (fixed in advance) for D6 and D4.
  HINDI_RETAINED_AT_DECISION = gate PASS at u3000.
  HINDI_PRESERVED_THROUGHOUT = retained at u3000 AND the D4-relative checks pass at every update AND D6 Hindi never
    drops between consecutive updates (own>other by > 5 pts or reversal by > 0.1)  -> distinguishes "learned Hindi
    early" from "kept Hindi throughout".
  D6 SUCCESS = PRIMARY Svarah PASS at u3000 AND HINDI_RETAINED_AT_DECISION.
Output: experiments/rootcause/d6_svarah_eval_u<update>.json (+ _hyps.jsonl) per update, and
        experiments/rootcause/d6_eval_trajectory.json (trajectory + final decision)
Usage: .venv310gpu/Scripts/python scripts/rc_d6_svarah_eval.py [--updates 1000,2000,3000] [--sets svarah,cv_dev,val_clean]
       [--limit N]  (--limit is for smoke tests only; a limited run is never a result)
       --dry_run    verification WITHOUT Svarah: Svarah files are only stat()-ed (size, mtime; never opened, never
                    read, never evaluated) before and after; the full scoring path is exercised on a stand-in
                    (v1_val_clean, 3 clips per language, D4 checkpoint), whose sha256 is verified unchanged.
"""
import os
import argparse
import hashlib
import json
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
from src.evaluation.metrics import cer, wer  # noqa: E402
from src.models.hybrid_rnnt_ctc import HybridRNNTCTC  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUNS = {"D6": "experiments/rootcause/d6_cv_english", "D4": "experiments/rootcause/d4_lr1e-4"}
SETS = {"svarah": "v1_test_svarah", "cv_dev": "v1_cv27_india_dev", "val_clean": "v1_val_clean"}


def sha(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def set_files(packed, name):
    fs = [packed / f"{name}.jsonl"]
    sets = {json.loads(l).get("pcm_set", name) for l in open(fs[0], encoding="utf-8")}
    return fs + [packed / f"{s}.pcm" for s in sorted(sets)]


def ctc_tok(model, f, ids):
    lg, ol = model(f, torch.tensor([f.size(1)], device=f.device))
    t = torch.tensor(ids, device=f.device)
    if len(t) == 0 or int(ol[0]) < len(t):
        return None
    return float(F.ctc_loss(lg.float().log_softmax(-1).transpose(0, 1), t[None], ol,
                            torch.tensor([len(t)], device=f.device), blank=0, reduction="sum")) / len(t)


@torch.no_grad()
def score(model, feat, tok, ds, idx, latin, deva, hyp_out, tag):
    srt = sorted(idx, key=lambda i: ds.items[i]["n"])
    partner = {i: srt[k + 1] if k + 1 < len(srt) else srt[k - 1] for k, i in enumerate(srt)} if len(srt) > 1 else {}
    sp, ns = [0.0, 0.0], [0.0, 0.0]
    refs, hyps, own, oth, rev, win = [], [], [], [], [], 0
    for i in idx:
        it = ds.items[i]
        w = torch.from_numpy(ds.wav(i).copy())[None].to(DEV)
        f = feat(w)
        lg, ol = model(f, torch.tensor([f.size(1)], device=DEV))
        h = tok.decode(greedy_ids(lg, ol)[0])
        hyps.append(h); refs.append(it["text"])
        hyp_out.write(json.dumps({"run": tag, "id": it["id"], "ref": it["text"], "hyp": h}, ensure_ascii=False) + "\n")
        e = f[0].mean(1)
        for acc, m in ((sp, e > e.quantile(0.5)), (ns, e < e.quantile(0.25))):
            x = f[:, m]
            if x.size(1) < 40:
                continue
            p = model(x, torch.tensor([x.size(1)], device=DEV))[0][0].float().softmax(-1)
            acc[0] += float(p[:, latin].sum()); acc[1] += float(p[:, deva].sum())
        if i in partner:
            a = ctc_tok(model, f, tok.encode(it["text"]))
            b = ctc_tok(model, f, tok.encode(ds.items[partner[i]]["text"]))
            c = ctc_tok(model, feat(torch.flip(w, [1])), tok.encode(it["text"]))
            if None not in (a, b, c):
                own.append(a); oth.append(b); rev.append(c); win += a < b
    n = len(own)
    lat = sum(1 for h in hyps if sum(ch.isascii() and ch.isalpha() for ch in h) > 0.5 * max(1, len(h.replace(" ", ""))))
    c, w_ = cer(refs, hyps), wer(refs, hyps)
    return {"clips": len(idx), "listening_pairs": n, "cer": round(c, 4), "wer": round(w_, 4),
            "char_accuracy_pct": round(100 * max(0.0, 1 - c), 2), "word_accuracy_pct": round(100 * max(0.0, 1 - w_), 2),
            "hyps_mostly_latin_pct": round(100 * lat / max(len(hyps), 1), 1),
            "latin_share_speech_frames_pct": round(100 * sp[0] / max(sp[0] + sp[1], 1e-9), 1),
            "latin_share_nonspeech_frames_pct": round(100 * ns[0] / max(ns[0] + ns[1], 1e-9), 1),
            "own_beats_other_pct": round(100 * win / max(n, 1), 1),
            "reversal_penalty": round((sum(rev) - sum(own)) / max(n, 1), 3)}


def hindi_gate(h6, h4):
    """Owner 2026-12-09 Hindi retention gate (v1_val_clean, all 675 Kathbath clips; D6 vs D4 at the SAME update)."""
    deva6 = round(100 - h6["latin_share_speech_frames_pct"], 1)
    c = {"own_other_ge_75": h6["own_beats_other_pct"] >= 75,
         "own_other_ge_D4_minus_5": h6["own_beats_other_pct"] >= h4["own_beats_other_pct"] - 5,
         "reversal_ge_0.5": h6["reversal_penalty"] >= 0.5,
         "reversal_ge_D4_minus_0.1": h6["reversal_penalty"] >= h4["reversal_penalty"] - 0.1,
         "cer_le_D4_plus_0.02": h6["cer"] <= h4["cer"] + 0.02,
         "devanagari_speech_share_ge_90": deva6 >= 90}
    rel = ("own_other_ge_D4_minus_5", "reversal_ge_D4_minus_0.1", "cer_le_D4_plus_0.02")
    return {"checks": c, "PASS": all(c.values()), "relative_to_D4_PASS": all(c[k] for k in rel),
            "values_D6_vs_D4": {"own_beats_other_pct": [h6["own_beats_other_pct"], h4["own_beats_other_pct"]],
                                "reversal_penalty": [h6["reversal_penalty"], h4["reversal_penalty"]],
                                "cer": [h6["cer"], h4["cer"]],
                                "char_accuracy_pct": [h6["char_accuracy_pct"], h4["char_accuracy_pct"]],
                                "word_accuracy_pct": [h6["word_accuracy_pct"], h4["word_accuracy_pct"]],
                                "devanagari_speech_share_pct": [deva6, round(100 - h4["latin_share_speech_frames_pct"], 1)]}}


def evaluate(a, update, packed, tok, latin, deva, feat, sets, tag_extra):
    ckpts = {}
    for r in a.runs.split(","):
        p = ROOT / RUNS[r] / f"ckpt_u{update:06d}.ckpt"
        assert p.exists(), f"missing checkpoint {p} (D6 must be trained first, with owner approval)"
        ckpts[r] = p
    tag = f"u{update}" + tag_extra
    out_json = ROOT / f"experiments/rootcause/d6_svarah_eval_{tag}.json"
    assert not out_json.exists(), f"{out_json} exists; refusing to overwrite"
    res = {"update": update, "smoke_test_not_a_result": bool(a.limit), "sets": sets,
           "checkpoints": {k: str(v) for k, v in ckpts.items()}, "results": {}}
    with open(out_json.with_name(out_json.stem + "_hyps.jsonl"), "w", encoding="utf-8") as hyp_out:
        for r, p in ckpts.items():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            cfg = ck.get("config", {})
            assert "svarah" not in str(cfg.get("train", "")).lower(), f"{r} trained on Svarah?! refusing"
            model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"])
            model.load_state_dict(ck["model"]); model.eval().to(DEV)
            res["results"][r] = {"train_set": cfg.get("train")}
            for s, name in sets.items():
                ds = PackedAudio(packed, name)
                for lg in sorted({it["language"] for it in ds.items}):
                    idx = [i for i, it in enumerate(ds.items) if it["language"] == lg]
                    if a.limit:
                        idx = idx[: a.limit]
                    m = score(model, feat, tok, ds, idx, latin, deva, hyp_out, f"{r}|u{update}|{s}|{lg}")
                    res["results"][r][f"{s}|{lg}"] = m
                    print(f"u{update}", r, s, lg, m, flush=True)
            del model
            torch.cuda.empty_cache()
    R, v = res["results"], {}
    if "D6" in R and "svarah|en" in R["D6"]:
        d6 = R["D6"]["svarah|en"]
        v.update({"PRIMARY_svarah_PASS": d6["latin_share_speech_frames_pct"] >= 80 and d6["hyps_mostly_latin_pct"] >= 80,
                  "svarah_own_other_ge_60": d6["own_beats_other_pct"] >= 60,
                  "svarah_reversal_ge_0.2": d6["reversal_penalty"] >= 0.2})
    if "D6" in R and "D4" in R:
        v["accuracy_report_d6_vs_d4 (reported, not a pass condition)"] = {
            k: {m: [R["D6"][k][m], R["D4"][k][m]] for m in ("char_accuracy_pct", "word_accuracy_pct", "cer", "wer")}
            for k in R["D6"] if "|" in k and k in R["D4"]}
        if "svarah|en" in R["D4"]:
            v["svarah_cer_d6_vs_d4"] = [R["D6"]["svarah|en"]["cer"], R["D4"]["svarah|en"]["cer"]]
        if "val_clean|hi" in R["D4"]:
            v["HINDI_GATE"] = hindi_gate(R["D6"]["val_clean|hi"], R["D4"]["val_clean|hi"])
            v["hinglish_report_only"] = hindi_gate(R["D6"]["val_clean|hi-en"], R["D4"]["val_clean|hi-en"])
            v["nptel_en_not_worse"] = R["D6"]["val_clean|en"]["cer"] <= R["D4"]["val_clean|en"]["cer"] + 0.02
    res["verdict"] = v
    out_json.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", default="1000,2000,3000", help="fixed in advance; the last one is the decision point")
    ap.add_argument("--sets", default="svarah,cv_dev,val_clean")
    ap.add_argument("--runs", default="D6,D4")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        return dry_run(a)
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "\u0900" <= t[:1] <= "\u097f"])
    feat = LogMel(80).to(DEV)
    sets = {}
    for s in a.sets.split(","):
        if (packed / f"{SETS[s]}.jsonl").exists():
            sets[s] = SETS[s]
        else:
            print("skip (not packed):", SETS[s])
    files = sorted({f for n in sets.values() for f in set_files(packed, n)})
    before = {f.name: sha(f) for f in files}
    ups = [int(u) for u in a.updates.split(",")]
    extra = f"_LIMIT{a.limit}_SMOKE" if a.limit else ""
    traj = {u: evaluate(a, u, packed, tok, latin, deva, feat, sets, extra) for u in ups}
    after = {f.name: sha(f) for f in files}
    assert after == before, "Svarah / evaluation files changed during evaluation!"
    final = traj[ups[-1]]["verdict"]
    summary = {"updates": ups, "decision_update": ups[-1], "smoke_test_not_a_result": bool(a.limit),
               "sha256_files": before, "sha256_after_verified_identical": True}
    if "HINDI_GATE" in final:
        g = {u: traj[u]["verdict"]["HINDI_GATE"] for u in ups}
        own6 = [g[u]["values_D6_vs_D4"]["own_beats_other_pct"][0] for u in ups]
        rev6 = [g[u]["values_D6_vs_D4"]["reversal_penalty"][0] for u in ups]
        drops = [(ups[k], ups[k + 1]) for k in range(len(ups) - 1)
                 if own6[k + 1] < own6[k] - 5 or rev6[k + 1] < rev6[k] - 0.1]
        summary["hindi_trajectory"] = {
            "D6_own_beats_other_pct": dict(zip(ups, own6)), "D6_reversal_penalty": dict(zip(ups, rev6)),
            "D4_own_beats_other_pct": {u: g[u]["values_D6_vs_D4"]["own_beats_other_pct"][1] for u in ups},
            "D4_reversal_penalty": {u: g[u]["values_D6_vs_D4"]["reversal_penalty"][1] for u in ups},
            "D6_cer": {u: g[u]["values_D6_vs_D4"]["cer"][0] for u in ups},
            "D4_cer": {u: g[u]["values_D6_vs_D4"]["cer"][1] for u in ups},
            "gate_PASS_by_update": {u: g[u]["PASS"] for u in ups},
            "relative_to_D4_PASS_by_update": {u: g[u]["relative_to_D4_PASS"] for u in ups},
            "D6_drops_between_updates (own -5 pts or reversal -0.1)": drops}
        summary["HINDI_RETAINED_AT_DECISION"] = g[ups[-1]]["PASS"]
        summary["HINDI_PRESERVED_THROUGHOUT"] = (g[ups[-1]]["PASS"] and not drops
                                                and all(g[u]["relative_to_D4_PASS"] for u in ups))
    if "PRIMARY_svarah_PASS" in final:
        summary["PRIMARY_svarah_PASS"] = final["PRIMARY_svarah_PASS"]
        summary["D6_SUCCESS (svarah PASS AND Hindi retained at decision update)"] = (
            final["PRIMARY_svarah_PASS"] and summary.get("HINDI_RETAINED_AT_DECISION", False))
    out = ROOT / f"experiments/rootcause/d6_eval_trajectory{extra}.json"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


def dry_run(a):
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    sv = [packed / f"v1_test_svarah{e}" for e in (".jsonl", ".pcm", ".meta.json")]
    st = lambda: {p.name: (os.stat(p).st_size, os.stat(p).st_mtime_ns) if p.exists() else None for p in sv}
    sv_before = st()
    rep = {"mode": "DRY RUN - Svarah not opened, read or evaluated", "svarah_files_stat_before": sv_before}
    ups = [int(u) for u in a.updates.split(",")]
    rep["checkpoints"] = {f"{r}_u{u}": (ROOT / d / f"ckpt_u{u:06d}.ckpt").exists() for r, d in RUNS.items() for u in ups}
    rep["cv_dev_packed"] = (packed / f"{SETS['cv_dev']}.jsonl").exists()
    stand = "v1_val_clean"
    files = set_files(packed, stand)
    h0 = {f.name: sha(f) for f in files}
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    feat = LogMel(80).to(DEV)
    ck = torch.load(ROOT / RUNS["D4"] / f"ckpt_u{ups[-1]:06d}.ckpt", map_location="cpu", weights_only=False)
    assert "svarah" not in str(ck.get("config", {}).get("train", "")).lower()
    model = HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); model.load_state_dict(ck["model"]); model.eval().to(DEV)
    ds = PackedAudio(packed, stand)
    rep["stand_in_scores_D4"] = {}
    with open(os.devnull, "w", encoding="utf-8") as dn:
        for lg in sorted({it["language"] for it in ds.items}):
            idx = [i for i, it in enumerate(ds.items) if it["language"] == lg][:3]
            rep["stand_in_scores_D4"][lg] = score(model, feat, tok, ds, idx, latin, deva, dn, "dry")
    hs = rep["stand_in_scores_D4"]["hi"]
    rep["hindi_gate_selftest (D4 vs itself, stand-in 3 clips; must be relative_to_D4_PASS)"] = hindi_gate(hs, hs)
    assert rep["hindi_gate_selftest (D4 vs itself, stand-in 3 clips; must be relative_to_D4_PASS)"]["relative_to_D4_PASS"]
    rep["stand_in_sha256_unchanged"] = {f.name: sha(f) for f in files} == h0
    rep["svarah_files_stat_after"] = st()
    rep["svarah_untouched"] = rep["svarah_files_stat_after"] == sv_before
    assert rep["stand_in_sha256_unchanged"] and rep["svarah_untouched"]
    out = ROOT / "data/d6_cv/svarah_eval_dry_run.json"
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
