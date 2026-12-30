"""Vaani EVALUATION set (2026-12-14, owner: "yes start"). Not for training, checkpoint selection or early stopping.

Source rows: experiments/vaani/metadata_all.jsonl.gz, Vaani TEST split only (0 speakers shared with Vaani train),
text rules passed (same as the training proposal). Target 1.0 h per language (hi / hinglish / en), sampled over row
groups and districts, <= 60 s per speaker. Audio is fetched and checked with exactly the same code and rules as the
training candidates (scripts/vaani_audit.py cmd_fetch). Outputs (new, refuses to overwrite):
  experiments/vaani/eval/{candidates.jsonl, candidates_qc.jsonl, proposed_eval_manifest.jsonl, eval_report.json}
  C:/STT-60db-data-c/raw/vaani_v1_eval/{hi,hi-en,en}/<original file name>
"""
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vaani_audit as va  # noqa: E402

TARGET_H = 1.0
SPK_CAP_S = 60
OVERSAMPLE = 1.25


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    E = va.OUT / "eval"
    if E.exists():
        sys.exit(f"refusing to overwrite {E}")
    E.mkdir(parents=True)
    rows = va.read_meta()
    train_spk = {r["speaker"] for r in rows if r["split"] == "train"}
    ok = [r for r in rows if not r["text_reject"] and r["split"] == "test"]
    rng = random.Random(va.SEED + 7)
    cand, plan = [], {}
    for L in ("hi", "hi-en", "en"):
        P = [dict(r, L=L) for r in ok if va.TARGET_CLASS[r["cls"]] == L]
        groups = collections.defaultdict(list)
        for r in P:
            groups[(r["file"], r["row_group"])].append(r)
        keys = sorted(groups)
        rng.shuffle(keys)
        spk, h = collections.Counter(), 0.0
        for g in keys:
            if h >= TARGET_H * OVERSAMPLE:
                break
            rs = groups[g][:]
            rng.shuffle(rs)
            for r in rs[:12]:
                if spk[r["speaker"]] + r["dur"] > SPK_CAP_S:
                    continue
                spk[r["speaker"]] += r["dur"]
                h += r["dur"] / 3600
                cand.append(r)
        plan[L] = {"test_pool_hours": round(sum(r["dur"] for r in P) / 3600, 2), "candidate_hours": round(h, 2),
                   "speakers": len(spk), "speakers_also_in_vaani_train": len(set(spk) & train_spk)}
    with open(E / "candidates.jsonl", "w", encoding="utf-8") as f:
        for r in cand:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(plan, indent=1), flush=True)
    va.OUT, va.RAW = E, Path("C:/STT-60db-data-c/raw/vaani_v1_eval")
    va.cmd_fetch(None)
    C = [json.loads(l) for l in open(E / "candidates_qc.jsonl", encoding="utf-8")]
    final, rep = [], {"plan": plan}
    for L in ("hi", "hi-en", "en"):
        good = [r for r in C if r["L"] == L and not r["audio_reject"]]
        rng.shuffle(good)
        sel, h = [], 0.0
        for r in good:
            if h >= TARGET_H:
                break
            sel.append(r)
            h += r["dur"] / 3600
        final += sel
        rep[L] = {"hours": round(h, 2), "clips": len(sel), "speakers": len({r["speaker"] for r in sel}),
                  "districts": len({r["district"] for r in sel}),
                  "top_states": collections.Counter(r["state"] for r in sel).most_common(5),
                  "audio_rejections": dict(collections.Counter(r["audio_reject"] for r in C
                                                               if r["L"] == L and r["audio_reject"]))}
    with open(E / "proposed_eval_manifest.jsonl", "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (E / "eval_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
