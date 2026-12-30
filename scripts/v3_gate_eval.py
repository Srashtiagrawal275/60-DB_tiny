"""V3 gate evaluation - READ-ONLY. PRE-REGISTERED 2026-12-14, BEFORE any V3 training. Nothing below may be changed
after the V3 gate run starts.

V3 changes ONLY the training data (configs/v3_gate.yaml vs configs/v2_gate.yaml): balanced shared-source set
v3_gate_train = Vaani hi/hinglish/en 10/10/10 h + NISP same-speaker hi/en + balanced MUCS hi/hinglish/en.
Two separate questions, two separate verdicts:
  A. SHORTCUT: does the output script follow the WORDS rather than the recording source / region / speaker?
  B. WORDS: does the model start writing real words?

Sets (never used for training, checkpoint selection or early stopping):
  vaani      v3_eval_vaani  Vaani TEST split, 1 h per language, 0 speakers in Vaani train
  nisp       v3_eval_nisp   32 NISP test speakers, the SAME people in Hindi and English
  + all V2 sets and probes (scripts/v2_gate_eval.py run_one: Svarah, CV hi/en, v1_val_clean, NISP monitor, MUCS
    mostly-English, reversed speech, CV-hi + CV-en splice) -> G1..G8 computed exactly as in V2, for comparison.

PRE-REGISTERED RULES (decision checkpoint = ckpt_u004000 of the V3 gate run):
 A. SHORTCUT PASS = S1..S5 all true AND G1 AND G2
  S1 Vaani English test: hypotheses mostly Latin >= 80 %
  S2 Vaani Hindi test: hypotheses mostly Latin <= 10 %
  S3 Vaani Hinglish test: Latin share of output letters >= 0.5 x Latin share of reference letters
  S4 NISP test speakers (same voices): English mostly Latin >= 80 % AND Hindi mostly Latin <= 10 %
  S5 Listening: own transcript beats another clip's transcript >= 75 % on Vaani en, Vaani hi, NISP en, NISP hi
  G1 Svarah (unseen source) mostly Latin >= 60 %      G2 CV Hindi test (unseen speakers) mostly Latin <= 10 %
 B. WORDS PASS = word accuracy >= 10 % (WER <= 0.90) on each of Vaani hi, Vaani en, NISP hi, NISP en
 Reported, not pass conditions: G3..G8, CER/WER for every set, Hindi-kept (G7), V2 gate u4000 on the same sets.
Usage: .venv310gpu/Scripts/python scripts/v3_gate_eval.py --ckpt TAG=path [--ckpt ...] --out NAME [--limit N]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v2_gate_eval as V2  # noqa: E402

E = V2.E
NEW = {"vaani": "v3_eval_vaani", "nisp": "v3_eval_nisp"}


def run_new(tag, ck_path, tok, latin, deva, feat, ds, limit, hyp_out):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    m = E.HybridRNNTCTC(ck["n_mels"], len(tok), **ck["preset"]); m.load_state_dict(ck["model"]); m.eval().to(E.DEV)
    R = {}
    lim = (lambda xs: xs[:limit]) if limit else (lambda xs: xs)
    for s in NEW:
        d = ds[s]
        for lg in sorted({it["language"] for it in d.items}):
            idx = lim([i for i, it in enumerate(d.items) if it["language"] == lg])
            R[f"{s}|{lg}"] = E.score(m, feat, tok, d, idx, latin, deva, hyp_out, f"{tag}|{s}|{lg}")
            print(tag, s, lg, R[f"{s}|{lg}"], flush=True)
    d = ds["vaani"]
    idx = lim([i for i, it in enumerate(d.items) if it["language"] == "hi-en"])
    out = [V2.letters(V2.out_ids(m, feat, d.wav(i)), tok) for i in idx]
    ref = [V2.letters(tok.encode(d.items[i]["text"]), tok) for i in idx]
    R["vaani_hinglish_letters"] = {"clips": len(idx), "output_latin_share_pct": V2.latin_share(out),
                                   "reference_latin_share_pct": V2.latin_share(ref)}
    del m; torch.cuda.empty_cache()
    return R


def verdict(R):
    s = {"S1_vaani_en_latin_ge_80": R["vaani|en"]["hyps_mostly_latin_pct"] >= 80,
         "S2_vaani_hi_latin_le_10": R["vaani|hi"]["hyps_mostly_latin_pct"] <= 10,
         "S3_vaani_hinglish_latin_follows_words": R["vaani_hinglish_letters"]["output_latin_share_pct"]
                                                  >= 0.5 * R["vaani_hinglish_letters"]["reference_latin_share_pct"],
         "S4_nisp_same_voice": R["nisp|en"]["hyps_mostly_latin_pct"] >= 80 and R["nisp|hi"]["hyps_mostly_latin_pct"] <= 10,
         "S5_listening": all(R[k]["own_beats_other_pct"] >= 75 for k in ("vaani|en", "vaani|hi", "nisp|en", "nisp|hi")),
         "G1_svarah_latin_ge_60": R["svarah|en"]["hyps_mostly_latin_pct"] >= 60,
         "G2_cv_hindi_latin_le_10": R["cv_hi|hi"]["hyps_mostly_latin_pct"] <= 10}
    w = {k: R[k]["wer"] <= 0.90 for k in ("vaani|hi", "vaani|en", "nisp|hi", "nisp|en")}
    return {"A_shortcut_checks": s, "A_SHORTCUT_PASS": all(s.values()), "B_words_checks": w,
            "B_WORDS_PASS": all(w.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="TAG=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only; a limited run is never a result")
    a = ap.parse_args()
    out = ROOT / "experiments/v3" / f"gate_eval_{a.out}.json"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = E.Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    latin = torch.tensor([i for i, t in enumerate(tok.itos) if t.isascii() and t.isalpha()])
    deva = torch.tensor([i for i, t in enumerate(tok.itos) if "ऀ" <= t[:1] <= "ॿ"])
    feat = E.LogMel(80).to(E.DEV)
    sets = {**V2.SETS, **NEW}
    ds = {k: E.PackedAudio(V2.PACKED, n) for k, n in sets.items()}
    files = sorted({f for n in sets.values() for f in E.set_files(V2.PACKED, n)}, key=str)
    assert all(f.exists() for f in files), [str(f) for f in files if not f.exists()]
    before = {str(f): E.sha(f) for f in files}
    res = {"smoke_test_not_a_result": bool(a.limit), "pre_registered": __doc__, "runs": {}}
    with open(out.with_name(out.stem + "_hyps.jsonl"), "w", encoding="utf-8") as hyp_out:
        for spec in a.ckpt:
            tag, p = spec.split("=", 1)
            R = V2.run_one(tag, ROOT / p, tok, latin, deva, feat, ds, a.limit, hyp_out)
            R.update(run_new(tag, ROOT / p, tok, latin, deva, feat, ds, a.limit, hyp_out))
            R["V2_GATE_for_comparison"] = V2.gate(R)
            R["V3_VERDICT"] = verdict(R)
            res["runs"][tag] = R
            print(tag, json.dumps(R["V3_VERDICT"]), flush=True)
    after = {str(f): E.sha(f) for f in files}
    assert before == after, "an evaluation file changed!"
    res["eval_files_sha256_unchanged"] = len(before)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
