"""NISP same-speaker Hindi + English proposal (2026-12-14, owner: "yes start"). No packing, no training.

Hindi: clips accepted by scripts/nisp_hi_align_check.py (experiments/nisp_hi_align/clips.jsonl), checked here with the
same per-clip QC as every V2 source (scripts/v2_pack.py qc: 1-20 s, characters, clipping, speaking rate, CTC
feasibility) after tn-v1 normalisation.
English: the SAME speakers' clips from the already QC'd packed set C:/STT-60db-data-c/packed/v2_en_nisp (read only).
Per speaker, English hours are matched to that speaker's Hindi hours (same voice, same mic, both languages).

  train  = NISP train-split speakers, excluding the 5 Hindi-L1 speakers of the V2 monitor set v2_mon_nisp_en
  eval   = NISP test-split speakers (never in training) - Hindi and English of the same people
Outputs (new; refuses to overwrite): experiments/nisp_hi_align/proposed_{train,eval}_manifest.jsonl, pair_report.json,
exports/nisp_hi_samples/ (10 Hindi clips + review.tsv/html, transcript check by listening).
"""
import collections
import html
import json
import random
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("soxr", types.ModuleType("soxr"))  # qc() does not resample; NISP wav16k is already 16 kHz
from v2_pack import norm, qc  # noqa: E402

A = ROOT / "experiments" / "nisp_hi_align"
EXP = ROOT / "exports" / "nisp_hi_samples"
SEED = 20261214


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for p in (A / "proposed_train_manifest.jsonl", A / "proposed_eval_manifest.jsonl", EXP):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    mon = {json.loads(l)["group"].split(":")[1] for l in open("D:/STT-60db-data/packed/v2_mon_nisp_en.jsonl",
                                                                  encoding="utf-8")}
    hi = [json.loads(l) for l in open(A / "clips.jsonl", encoding="utf-8")]
    hi = [r for r in hi if r["accepted"]]
    rej = collections.Counter()
    hi_ok = []
    for r in hi:
        x, sr = sf.read(r["wav"], dtype="int16")
        assert sr == 16000
        r["text"] = norm(r["raw_text"])
        why = qc(x, r["text"], "devanagari")
        if why:
            rej[why] += 1
            continue
        hi_ok.append(r)
    en = [json.loads(l) for l in open("C:/STT-60db-data-c/packed/v2_en_nisp.jsonl", encoding="utf-8")]
    en_by = collections.defaultdict(list)
    for r in en:
        spk = r["group"].split(":")[1]
        if spk.startswith("Hin_"):
            en_by[spk].append(r)
    hi_by = collections.defaultdict(list)
    for r in hi_ok:
        hi_by[r["speaker"]].append(r)
    rng = random.Random(SEED)
    sets = {"train": [], "eval": []}
    for spk in sorted(hi_by):
        split = hi_by[spk][0]["nisp_split"]
        if split == "train" and spk in mon:
            continue
        target = "train" if split == "train" else "eval"
        h_hi = sum(r["dur"] for r in hi_by[spk])
        E = en_by.get(spk, [])[:]
        rng.shuffle(E)
        got, h_en = [], 0.0
        for r in E:
            if h_en >= h_hi:
                break
            got.append(r)
            h_en += r["n"] / 16000
        for r in hi_by[spk]:
            sets[target].append({"id": r["id"], "language": "hi", "source": "nisp_hi", "speaker": spk,
                                 "gender": r["gender"], "nisp_split": split, "wav": r["wav"],
                                 "raw_text": r["raw_text"], "text": r["text"], "dur": r["dur"],
                                 "alignment": {"part": r["part"], "utt": r["utt"],
                                               "chars_per_active_s": r["chars_per_active_s"]}})
        for r in got:
            sets[target].append({"id": r["id"], "language": "en", "source": "nisp_en", "speaker": spk,
                                 "gender": r["gender"], "nisp_split": split, "wav": r["audio_src"],
                                 "raw_text": r["raw_text"], "text": r["text"], "dur": round(r["n"] / 16000, 3),
                                 "packed_ref": {"set": "v2_en_nisp", "offset": r["offset"], "n": r["n"]}})
    rep = {"hindi_qc_rejections": dict(rej), "monitor_speakers_excluded_from_train": sorted(mon & set(hi_by))}
    for k, S in sets.items():
        with open(A / f"proposed_{k}_manifest.jsonl", "w", encoding="utf-8") as f:
            for r in S:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rep[k] = {L: {"hours": round(sum(r["dur"] for r in S if r["language"] == L) / 3600, 2),
                      "clips": sum(1 for r in S if r["language"] == L),
                      "speakers": len({r["speaker"] for r in S if r["language"] == L})} for L in ("hi", "en")}
        rep[k]["speakers_with_both"] = len({r["speaker"] for r in S if r["language"] == "hi"}
                                           & {r["speaker"] for r in S if r["language"] == "en"})
        rep[k]["female_hours"] = round(sum(r["dur"] for r in S if r["gender"] in ("f", "female")) / 3600, 2)
    # 10 Hindi listening samples (transcript-match check), from train + eval, different speakers
    EXP.mkdir(parents=True)
    pool = [r for r in sets["train"] + sets["eval"] if r["language"] == "hi"]
    rng.shuffle(pool)
    picks, seen = [], set()
    for r in pool:
        if r["speaker"] not in seen:
            picks.append(r); seen.add(r["speaker"])
        if len(picks) == 10:
            break
    with open(EXP / "review.tsv", "w", encoding="utf-8") as f, open(EXP / "review.html", "w", encoding="utf-8") as h:
        f.write("file\tdecision(MATCH/WRONG_SENTENCE/PARTIAL)\tnotes\tspeaker\tdur_s\ttranscript\tid\n")
        h.write("<meta charset='utf-8'><h2>NISP Hindi: does the audio say this sentence?</h2><table>")
        for i, r in enumerate(picks, 1):
            fn = f"nisp_hi_{i:02d}.wav"
            shutil.copyfile(r["wav"], EXP / fn)
            f.write(f"{fn}\t\t\t{r['speaker']}\t{r['dur']}\t{r['raw_text']}\t{r['id']}\n")
            h.write(f"<tr><td>{fn}</td><td><audio controls preload=none src='{fn}'></audio></td>"
                    f"<td>{html.escape(r['raw_text'])}</td><td>{r['speaker']}, {r['dur']} s</td></tr>")
        h.write("</table>")
    (A / "pair_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
