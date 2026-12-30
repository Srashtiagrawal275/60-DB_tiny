"""Balanced MUCS part for the combined set (owner 2026-12-14: "yes add MUCS"). No new audio, no packing, no training.

Source: MUCS clips already in D:/STT-60db-data/packed/v2_pool.jsonl (they passed every V2 rule: no digits, no unknown
token, 1-20 s, no evaluation transcript or speaker, repeat caps, per-clip audio QC). Read only.
Language by words in the training text: hi = no English word; hinglish = >= 2 English words and < 70 % English;
en = >= 70 % English words. (Clips with exactly one English word are not used, as for Vaani.)
Equal hours per language = all MUCS English (the limit), with the same hours of Hindi and Hinglish sampled with the seed,
round-robin over MUCS speaker groups (<= 60 s per group for hi / hinglish) to spread speakers.
Output (new, refuses to overwrite): experiments/mucs_balanced/{proposed_train_manifest.jsonl, report.json}
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "mucs_balanced"
LAT = re.compile(r"[a-z]")
DEV = re.compile(r"[\u0900-\u097F]")
SEED = 20261214
GROUP_CAP_S = 60


def cls(text):
    w = text.split()
    en = sum(1 for x in w if LAT.search(x) and not DEV.search(x))
    if en / len(w) >= 0.7:
        return "en"
    if en == 0:
        return "hi"
    return "hi-en" if en >= 2 else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    R = [json.loads(l) for l in open("D:/STT-60db-data/packed/v2_pool.jsonl", encoding="utf-8")
         if '"hien_mucs_v1"' in l]
    by = collections.defaultdict(list)
    for r in R:
        c = cls(r["text"])
        if c:
            r["L"] = c
            r["dur"] = round(r["n"] / 16000, 3)
            by[c].append(r)
    target_h = sum(r["dur"] for r in by["en"]) / 3600
    rng = random.Random(SEED)
    sel = list(by["en"])
    for L in ("hi", "hi-en"):
        groups = collections.defaultdict(list)
        for r in by[L]:
            groups[r["group"]].append(r)
        keys = sorted(groups)
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(groups[k])
        used, h, i = collections.Counter(), 0.0, 0
        while h < target_h and any(groups[k] for k in keys):
            for k in keys:
                if h >= target_h:
                    break
                if groups[k] and used[k] + groups[k][-1]["dur"] <= GROUP_CAP_S:
                    r = groups[k].pop()
                    used[k] += r["dur"]
                    h += r["dur"] / 3600
                    sel.append(r)
                elif groups[k]:
                    groups[k] = []
    with open(OUT / "proposed_train_manifest.jsonl", "w", encoding="utf-8") as f:
        for r in sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {L: {"hours": round(sum(r["dur"] for r in sel if r["L"] == L) / 3600, 2),
               "clips": sum(1 for r in sel if r["L"] == L),
               "speaker_groups": len({r["group"] for r in sel if r["L"] == L}),
               "available_hours": round(sum(r["dur"] for r in by[L]) / 3600, 2)} for L in ("hi", "hi-en", "en")}
    rep["note"] = "English = all MUCS English (limit); Hindi/Hinglish matched to it"
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
