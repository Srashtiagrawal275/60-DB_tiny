"""V5 data audit (read-only): measure transcript and audio quality of the training data, not just its hours.
Covers every unique clip of the current training list (v4_full_w4, the "338 h" set) using the label scan
(experiments/v5/label_scan/scan.jsonl: final_u036200 CTC hypothesis per clip) plus the audio itself.
Writes only experiments/v5/data_audit/.      .venv310gpu/Scripts/python scripts/v5_data_audit.py

Per source, before and after the V5 cleanup (exclude_v5.jsonl):
 1 transcript vs audio  CER buckets; word-level alignment of model hypothesis vs transcript:
                        "transcript has words not heard" (model deletions) and "speech missing from transcript"
                        (model insertions) - flagged only when large (>= 3 words AND >= 30 % of the transcript),
                        because a model error rate of ~25 % is normal
 2 language label       script of the transcript vs its label (en with Devanagari; hi with many Latin words;
                        hi-en with no Latin words) and script of what the model heard
 3 duplicates           exact duplicate audio (sha256 of PCM), same transcript + same speaker, transcript reuse
 4 clipped edges        speech energy in the first/last 30 ms within 6 dB of the clip's speech level
 5 recording quality    SNR and speech activity (score() of the V5 prep), digital clipping
 6 spelling             Devanagari variants (nukta, chandrabindu/anusvara), British/American, apostrophe variants
IMPORTANT: 1 and part of 2 use the model's hypothesis, which has its own errors; the numbers are upper bounds on
label problems. A human listening sample is the ground truth (exports/audit_listen/ if run with --export).
"""
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "experiments" / "v5" / "data_audit"
PD = Path("D:/STT-60db-data/packed")
SR = 16000
DEV = re.compile(r"[\u0900-\u097F]")
LATW = re.compile(r"^[a-z']+$")
_DS = None


def ds():
    global _DS
    if _DS is None:
        from src.data.packed import PackedAudio
        _DS = PackedAudio(PD, "v4_full_w4")
    return _DS


def audio_stats(k):
    from v5_cv28_pack import score
    w = ds().wav(k)                                       # float32 in [-1, 1]
    pcm = np.clip(np.round(w * 32768), -32768, 32767).astype(np.int16)
    snr, act = score(pcm)
    fr = 160; m = len(w) // fr
    e = 10 * np.log10(np.maximum((w[:m * fr].reshape(m, fr) ** 2).mean(1), 1e-10))
    speech = np.percentile(e, 90)
    edge = lambda seg: float(np.max(seg)) if len(seg) else -100.0  # noqa: E731
    return {"sha": hashlib.sha256(pcm.tobytes()).hexdigest()[:20], "snr": round(snr, 1), "act": round(act, 3),
            "clip": float((np.abs(w) > 0.999).mean()),
            "start_cut": bool(edge(e[:3]) > speech - 6), "end_cut": bool(edge(e[-3:]) > speech - 6)}


def word_align(ref, hyp):
    """counts of (deleted ref words, inserted hyp words) in a min-edit alignment"""
    r, h = ref.split(), hyp.split()
    n, m = len(r), len(h)
    D = np.zeros((n + 1, m + 1), dtype=np.int32); D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, de, ins = n, m, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            de += 1; i -= 1
        else:
            ins += 1; j -= 1
    return de, ins


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    excl = {json.loads(l)["id"] for l in open(ROOT / "experiments/v5/label_scan/exclude_v5.jsonl", encoding="utf-8")}
    scan = {}
    for l in open(ROOT / "experiments/v5/label_scan/scan.jsonl", encoding="utf-8"):
        r = json.loads(l); scan[r["id"]] = r
    d = ds()
    first = {}
    for k, it in enumerate(d.items):
        first.setdefault(it["id"], k)
    ids = sorted(first, key=lambda i: first[i])
    print(f"{len(ids)} unique clips; audio pass ...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex:
        A = list(ex.map(audio_stats, [first[i] for i in ids], chunksize=256))
    print(f"audio pass {time.time() - t0:.0f}s", flush=True)
    sha_count = Counter(a["sha"] for a in A)
    txt_spk = Counter((d.items[first[i]]["text"], d.items[first[i]]["group"]) for i in ids)
    rows = []
    for i, a in zip(ids, A):
        it, s = d.items[first[i]], scan[i]
        de, ins = word_align(s["ref"], s["hyp"])
        nw = max(len(s["ref"].split()), 1)
        txt = it["text"]; lat = [w for w in txt.split() if LATW.match(w)]
        lang = it["language"]
        lab = ("en_has_devanagari" if lang == "en" and DEV.search(txt) else
               "hi_mostly_latin" if lang == "hi" and len(lat) / max(len(txt.split()), 1) > 0.5 else
               "hien_no_latin" if lang == "hi-en" and not lat else
               "hien_no_devanagari" if lang == "hi-en" and not DEV.search(txt) else None)
        heard = ("heard_devanagari_for_en" if lang == "en" and DEV.search(s["hyp"]) and len(DEV.findall(s["hyp"])) > 0.5 * len(s["hyp"].replace(" ", "")) else
                 "heard_latin_for_hi" if lang == "hi" and s["hyp"] and not DEV.search(s["hyp"]) else None)
        rows.append({"id": i, "source": it["source"], "language": lang, "sec": it["n"] / SR, "excluded": i in excl,
                     "cer": s["cer"], "len_ratio": s["len_ratio"],
                     "extra_words_in_transcript": de >= 3 and de / nw >= 0.3,
                     "speech_missing_from_transcript": ins >= 3 and ins / nw >= 0.3,
                     "label_issue": lab, "heard_issue": heard,
                     "dup_audio": sha_count[a["sha"]] > 1, "dup_text_same_speaker": txt_spk[(txt, it["group"])] > 1,
                     **{k: a[k] for k in ("snr", "act", "clip", "start_cut", "end_cut")}})
    with open(OUT / "rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # spelling consistency over the transcripts actually kept
    words = Counter(w for i in ids if i not in excl for w in d.items[first[i]]["text"].split())
    def skel(w):
        return w.replace("\u093c", "").replace("\u0901", "\u0902")
    groups = defaultdict(list)
    for w, c in words.items():
        if DEV.search(w):
            groups[skel(w)].append((w, c))
    dev_var = {k: v for k, v in groups.items() if len(v) > 1}
    tok_dev = sum(c for w, c in words.items() if DEV.search(w))
    tok_var = sum(min(c for _, c in v) for v in dev_var.values())
    BA = [("colour", "color"), ("centre", "center"), ("favourite", "favorite"), ("theatre", "theater"), ("realise", "realize"),
          ("organise", "organize"), ("programme", "program"), ("neighbour", "neighbor"), ("behaviour", "behavior"),
          ("travelling", "traveling"), ("grey", "gray"), ("metre", "meter"), ("labour", "labor"), ("honour", "honor")]
    APO = [("dont", "don't"), ("its", "it's"), ("im", "i'm"), ("cant", "can't"), ("didnt", "didn't"), ("thats", "that's"),
           ("doesnt", "doesn't"), ("isnt", "isn't"), ("wont", "won't"), ("youre", "you're")]
    spell = {"devanagari_words_with_2plus_spellings": len(dev_var),
             "devanagari_tokens_in_minority_spelling_pct": round(100 * tok_var / max(tok_dev, 1), 2),
             "top_devanagari_variants": sorted(([v for v in dev_var.values()]), key=lambda v: -sum(c for _, c in v))[:15],
             "british_american_pairs_both_used": {f"{a}/{b}": [words[a], words[b]] for a, b in BA if words[a] and words[b]},
             "apostrophe_pairs_both_used": {f"{a}/{b}": [words[a], words[b]] for a, b in APO if words[a] and words[b]}}

    def summ(rs):
        h = sum(r["sec"] for r in rs) / 3600 or 1e-9
        H = lambda f: round(100 * sum(r["sec"] for r in rs if f(r)) / 3600 / h, 1)  # noqa: E731  % of hours
        return {"clips": len(rs), "hours": round(h, 1),
                "cer_pct_hours": {"<=10%": H(lambda r: r["cer"] <= .1), "10-30%": H(lambda r: .1 < r["cer"] <= .3),
                                  "30-60%": H(lambda r: .3 < r["cer"] <= .6), ">60%": H(lambda r: r["cer"] > .6)},
                "extra_words_in_transcript_pct": H(lambda r: r["extra_words_in_transcript"]),
                "speech_missing_from_transcript_pct": H(lambda r: r["speech_missing_from_transcript"]),
                "label_script_issue_pct": H(lambda r: r["label_issue"]),
                "label_issue_types": dict(Counter(r["label_issue"] for r in rs if r["label_issue"])),
                "model_heard_other_script_pct": H(lambda r: r["heard_issue"]),
                "dup_audio_pct": H(lambda r: r["dup_audio"]), "dup_text_same_speaker_pct": H(lambda r: r["dup_text_same_speaker"]),
                "start_cut_pct": H(lambda r: r["start_cut"]), "end_cut_pct": H(lambda r: r["end_cut"]),
                "snr_below_15db_pct": H(lambda r: r["snr"] < 15), "snr_median_db": float(np.median([r["snr"] for r in rs])),
                "low_activity_pct": H(lambda r: r["act"] < 0.25), "digital_clipping_pct": H(lambda r: r["clip"] > 0.001)}
    by = defaultdict(list)
    for r in rows:
        by[f"{r['source']}|{r['language']}"].append(r)
    S = {"note": "model-based measures are upper bounds; see docstring",
         "ALL_before_cleanup": summ(rows), "ALL_after_cleanup": summ([r for r in rows if not r["excluded"]]),
         "per_source_after_cleanup": {k: summ([r for r in v if not r["excluded"]]) for k, v in sorted(by.items())
                                      if any(not r["excluded"] for r in v)},
         "spelling": spell}
    (OUT / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: S[k] for k in ("ALL_before_cleanup", "ALL_after_cleanup")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
