"""Vaani English evaluation set raised to 1 h (owner 2026-12-14: "make English test 1 hour").

Same source and rules as scripts/vaani_eval_build.py (Vaani TEST split only, text rules passed, same audio QC code),
but English only, with a looser sampling (<= 120 s per speaker, up to 40 clips per row group) because the English test
pool is small (3.1 h). The earlier 0.44 h English eval is kept unchanged (not deleted).
Outputs (new, refuses to overwrite):
  experiments/vaani/eval_en_1h/{candidates.jsonl, candidates_qc.jsonl, eval_en_report.json}
  experiments/vaani/eval/proposed_eval_manifest_v2.jsonl = Hindi + Hinglish from the first eval + this English
  audio: C:/STT-60db-data-c/raw/vaani_v1_eval_en1h/en/
"""
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vaani_audit as va  # noqa: E402

TARGET_H = 1.0
SPK_CAP_S = 120
PER_GROUP = 40
OVERSAMPLE = 1.15


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    E = va.OUT / "eval_en_1h"
    V2 = va.OUT / "eval" / "proposed_eval_manifest_v2.jsonl"
    for p in (E, V2):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    E.mkdir(parents=True)
    rows = va.read_meta()
    train_spk = {r["speaker"] for r in rows if r["split"] == "train"}
    P = [dict(r, L="en") for r in rows if not r["text_reject"] and r["split"] == "test" and r["cls"] == "en"]
    rng = random.Random(va.SEED + 11)
    groups = collections.defaultdict(list)
    for r in P:
        groups[(r["file"], r["row_group"])].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    spk, h, cand = collections.Counter(), 0.0, []
    for g in keys:
        if h >= TARGET_H * OVERSAMPLE:
            break
        rs = groups[g][:]
        rng.shuffle(rs)
        for r in rs[:PER_GROUP]:
            if spk[r["speaker"]] + r["dur"] > SPK_CAP_S:
                continue
            spk[r["speaker"]] += r["dur"]
            h += r["dur"] / 3600
            cand.append(r)
    with open(E / "candidates.jsonl", "w", encoding="utf-8") as f:
        for r in cand:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("candidates", round(h, 2), "h", len(spk), "speakers", "in vaani train:", len(set(spk) & train_spk), flush=True)
    va.OUT, va.RAW = E, Path("C:/STT-60db-data-c/raw/vaani_v1_eval_en1h")
    va.cmd_fetch(None)
    C = [json.loads(l) for l in open(E / "candidates_qc.jsonl", encoding="utf-8")]
    good = [r for r in C if not r["audio_reject"]]
    rng.shuffle(good)
    sel, hh = [], 0.0
    for r in good:
        if hh >= TARGET_H:
            break
        sel.append(r)
        hh += r["dur"] / 3600
    first = [json.loads(l) for l in open(va.ROOT / "experiments/vaani/eval/proposed_eval_manifest.jsonl",
                                         encoding="utf-8")]
    with open(V2, "w", encoding="utf-8") as f:
        for r in [x for x in first if x["L"] in ("hi", "hi-en")] + sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {"en": {"hours": round(hh, 2), "clips": len(sel), "speakers": len({r["speaker"] for r in sel}),
                  "districts": len({r["district"] for r in sel}),
                  "speakers_in_vaani_train": len({r["speaker"] for r in sel} & train_spk),
                  "top_states": collections.Counter(r["state"] for r in sel).most_common(6),
                  "female_hours": round(sum(r["dur"] for r in sel if r["gender"] == "Female") / 3600, 2),
                  "audio_rejections": dict(collections.Counter(r["audio_reject"] for r in C if r["audio_reject"]))},
           "manifest_v2": str(V2)}
    (E / "eval_en_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
