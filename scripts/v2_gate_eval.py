"""V2 gate evaluation - READ-ONLY. Pre-registered 2026-12-11, BEFORE any V2 training (docs/V2_FIX_PLAN.md §5).

Answers one question: does the model LISTEN to the words (and pick the language from them), rather than recognise a
recording channel? Metric code is the existing one (scripts/rc_d6_svarah_eval.py: score, hindi-gate quantities), so
numbers are comparable with D4/D6/D8a. Read-only guarantees as before: memmap "r", sha256 of every evaluation file
before/after, eval mode + no_grad, refuses a checkpoint whose config trains on Svarah, refuses to overwrite.

Sets (all clips unless noted; never used for training, checkpoint selection or early stopping):
  svarah      v1_test_svarah (unseen channel, Indian English)        cv_hi   v1_cv27_hi_test (CV Hindi, unseen speakers)
  cv_en       v1_cv27_india_dev (CV English, unseen speakers)       val     v1_val_clean (NPTEL en / Kathbath hi / MUCS hi-en)
  nisp_en     v2_mon_nisp_en (23 unseen NISP speakers, 5 L1 groups)
  mucs_en     v1_test_mucs clips whose reference is >= 70 % English words (English inside Hinglish, same speaker+mic)
Probes:  reversed speech (time-reversed audio, unintelligible): script of the output, NPTEL-en and CV-en
         splice CV-hi + CV-en (0.3 s gap): script of each half (language must follow the words, not stick)

PRE-REGISTERED GATE (decision checkpoint = the last update given; nothing below may be changed after training):
  G1 Svarah: hypotheses mostly Latin >= 60 %                              (D8a u3000: 9.2 %)
  G2 CV Hindi test: hypotheses mostly Latin <= 10 %                       (D8a: 10.1 %)
  G3 CV English dev: hypotheses mostly Latin >= 80 %                      (D8a: 80.8 %)
  G4 MUCS mostly-English clips: Latin share of output letters >= 50 %     (D8a: ~3 %)
  G5 Reversed NPTEL English: Latin share of output letters <= 50 %        (D8a: 98.2 %)
  G6 Listening on English: reversal penalty >= 0.3 AND own>other >= 75 % on each of Svarah, CV-en dev, NISP monitor
  G7 Hindi kept: v1_val_clean hi own>other >= 94 %, CER <= 0.72, Devanagari share of speech frames >= 90 %
  G8 Splice CV-hi + CV-en: second half (English) Latin share >= 50 %       (D8a: 10 %)
  GATE PASS = G1..G8 all true. Reported, not pass conditions: CER / WER / character and word accuracy for every set,
  Hinglish CER (D8a 0.840), NISP monitor CER, reversed CV-en script.
Usage: .venv310gpu/Scripts/python scripts/v2_gate_eval.py --ckpt TAG=path/to/ckpt [--ckpt TAG2=...] --out NAME [--limit N]
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import rc_d6_svarah_eval as E  # noqa: E402

PACKED = Path("D:/STT-60db-data/packed")
SETS = {"svarah": "v1_test_svarah", "cv_hi": "v1_cv27_hi_test", "cv_en": "v1_cv27_india_dev", "val": "v1_val_clean",
        "nisp_en": "v2_mon_nisp_en", "mucs": "v1_test_mucs"}
SR = 16000


def letters(ids, tok):
    lat = sum(1 for i in ids if tok.itos[i].isascii() and tok.itos[i].isalpha())
    dev = sum(1 for i in ids if "\u0900" <= tok.itos[i][:1] <= "\u097f")
    return lat, dev


@torch.no_grad()
def out_ids(model, feat, w):
    f = feat(torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))[None].to(E.DEV))
    lg, ol = model(f, torch.tensor([f.size(1)], device=E.DEV))
    return [i for i in lg[0, :int(ol[0])].argmax(-1).tolist()]


def latin_share(rows):
    a = sum(r[0] for r in rows); b = sum(r[1] for r in rows)
    return round(100 * a / max(a + b, 1), 1)


def english_word_frac(text):
    w = text.split()
    return sum(x.isascii() for x in w) / max(len(w), 1)


def run_one(tag, ck_path, tok, latin, deva, feat, ds, limit, hyp_out):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    assert "svarah" not in str(cfg.get("train", "")).lower(), f"{tag} trained on Svarah?! refusing"
    m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
    R = {"checkpoint": str(ck_path), "train_set": cfg.get("train"), "update": ck.get("state", {}).get("update")}
    lim = (lambda xs: xs[:limit]) if limit else (lambda xs: xs)
    for s in ("svarah", "cv_hi", "cv_en", "val", "nisp_en"):
        d = ds[s]
        for lg in sorted({it["language"] for it in d.items}):
            idx = lim([i for i, it in enumerate(d.items) if it["language"] == lg])
            R[f"{s}|{lg}"] = E.score(m, feat, tok, d, idx, latin, deva, hyp_out, f"{tag}|{s}|{lg}")
            print(tag, s, lg, R[f"{s}|{lg}"], flush=True)
    mu = ds["mucs"]
    mi = lim([i for i, it in enumerate(mu.items) if english_word_frac(it["text"]) >= 0.7])
    rows = [letters(out_ids(m, feat, mu.wav(i)), tok) for i in mi]
    ref = [letters(tok.encode(mu.items[i]["text"]), tok) for i in mi]
    R["mucs_mostly_english"] = {"clips": len(mi), "output_latin_share_pct": latin_share(rows), "reference_latin_share_pct": latin_share(ref)}
    for s, lg in (("val", "en"), ("cv_en", "en")):
        d = ds[s]; idx = lim([i for i, it in enumerate(d.items) if it["language"] == lg])
        R[f"reversed|{s}|{lg}"] = {"clips": len(idx), "output_latin_share_pct": latin_share([letters(out_ids(m, feat, d.wav(i)[::-1]), tok) for i in idx]),
                                   "normal_output_latin_share_pct": latin_share([letters(out_ids(m, feat, d.wav(i)), tok) for i in idx])}
    rng = random.Random(11)
    hi = [i for i, it in enumerate(ds["cv_hi"].items) if 2 * SR <= it["n"] <= 8 * SR]
    en = [i for i, it in enumerate(ds["cv_en"].items) if 2 * SR <= it["n"] <= 8 * SR]
    n = min(limit or 200, len(hi), len(en)); hi, en = rng.sample(hi, n), rng.sample(en, n)
    gap = np.zeros(int(0.3 * SR), np.float32); first, second = [], []
    for a, b in zip(hi, en):
        wa, wb = ds["cv_hi"].wav(a), ds["cv_en"].wav(b)
        ids = out_ids(m, feat, np.concatenate([wa, gap, wb]))
        cut = int(round((len(wa) + len(gap) / 2) / SR / 0.04))
        first.append(letters([i for i in ids[:cut] if i], tok)); second.append(letters([i for i in ids[cut:] if i], tok))
    R["splice_cvhi_cven"] = {"pairs": n, "first_half_hindi_latin_pct": latin_share(first), "second_half_english_latin_pct": latin_share(second)}
    del m; torch.cuda.empty_cache()
    return R


def gate(R):
    v = R
    g = {"G1_svarah_latin_ge_60": v["svarah|en"]["hyps_mostly_latin_pct"] >= 60,
         "G2_cv_hindi_latin_le_10": v["cv_hi|hi"]["hyps_mostly_latin_pct"] <= 10,
         "G3_cv_english_latin_ge_80": v["cv_en|en"]["hyps_mostly_latin_pct"] >= 80,
         "G4_mucs_english_latin_ge_50": v["mucs_mostly_english"]["output_latin_share_pct"] >= 50,
         "G5_reversed_nptel_latin_le_50": v["reversed|val|en"]["output_latin_share_pct"] <= 50,
         "G6_english_listening": all(v[k]["reversal_penalty"] >= 0.3 and v[k]["own_beats_other_pct"] >= 75
                                     for k in ("svarah|en", "cv_en|en", "nisp_en|en")),
         "G7_hindi_kept": v["val|hi"]["own_beats_other_pct"] >= 94 and v["val|hi"]["cer"] <= 0.72
                          and 100 - v["val|hi"]["latin_share_speech_frames_pct"] >= 90,
         "G8_splice_english_half_latin_ge_50": v["splice_cvhi_cven"]["second_half_english_latin_pct"] >= 50}
    return {"checks": g, "GATE_PASS": all(g.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="TAG=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only; a limited run is never a result")
    a = ap.parse_args()
    out = ROOT / "experiments/v2" / f"gate_eval_{a.out}.json"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "\u0900" <= t[:1] <= "\u097f"])
    feat = E.LogMel(80).to(E.DEV)
    ds = {k: E.PackedAudio(PACKED, n) for k, n in SETS.items()}
    files = sorted({f for n in SETS.values() for f in E.set_files(PACKED, n)}, key=str)
    assert all(f.exists() for f in files), [str(f) for f in files if not f.exists()]
    before = {str(f): E.sha(f) for f in files}
    res = {"smoke_test_not_a_result": bool(a.limit), "pre_registered": __doc__, "runs": {}}
    with open(out.with_name(out.stem + "_hyps.jsonl"), "w", encoding="utf-8") as hyp_out:
        for spec in a.ckpt:
            tag, p = spec.split("=", 1)
            R = run_one(tag, ROOT / p, tok, latin, deva, feat, ds, a.limit, hyp_out)
            R["GATE"] = gate(R)
            res["runs"][tag] = R
            print(tag, json.dumps(R["GATE"]), flush=True)
    after = {str(f): E.sha(f) for f in files}
    assert before == after, "an evaluation file changed!"
    res["eval_files_sha256_unchanged"] = len(before)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
