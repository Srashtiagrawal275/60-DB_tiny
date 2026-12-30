"""V5 step 2 (owner 2026-12-18, docs/ACCURACY_IMPROVEMENT_PLAN.md): select the UNUSED usable Vaani clips.

Input : experiments/vaani/metadata_all.jsonl.gz (full text audit of every Vaani row, scripts/vaani_audit.py: same text
        rules as the clips already in training), the current training list v4_full_w4 and the eval list v3_eval_vaani.
Output: experiments/v5/vaani_select.jsonl (one row per selected clip, with parquet file / row group / row, so the Kaggle
        job reads only the row groups it needs) + experiments/v5/vaani_select_summary.json.

Rules
  - usable = passed the Vaani text rules (text_reject is None); classes hi / hinglish / en.
  - NEVER the Vaani test split (our Vaani test set comes from it; it stays untouched as a public benchmark).
  - never a clip already in training (v4_full_w4) or in v3_eval_vaani.
  - role "dev": a speaker-disjoint tuning set from the Vaani VALIDATION split (hi 1 h, hinglish 1 h, en 0.6 h,
    <= 60 s per speaker). Used to tune the language model / beam search and pick checkpoints - never trained on.
  - role "train": every other usable clip of the train + validation splits.
Audio checks (SNR, activity, clipping, speaking rate, CTC feasibility, duplicates) run in the Kaggle job.
"""
import collections
import gzip
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "v5"
PACKED = Path("D:/STT-60db-data/packed")
SEED = 20261218
T = {"hi": "hi", "hinglish": "hi-en", "en": "en"}
DEV_H = {"hi": 1.0, "hi-en": 1.0, "en": 0.6}
DEV_SPK_CAP_S = 60


def ids(name):
    return {json.loads(l)["id"] for l in open(PACKED / f"{name}.jsonl", encoding="utf-8")}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "vaani_select.jsonl"
    assert not dst.exists(), f"{dst} exists; refusing to overwrite"
    used, ev = ids("v4_full_w4"), ids("v3_eval_vaani")
    rows = [json.loads(l) for l in gzip.open(ROOT / "experiments/vaani/metadata_all.jsonl.gz", "rt", encoding="utf-8")]
    meta = {r["id"]: r for r in rows}
    ev_spk = {meta[i]["speaker"] for i in ev}
    free = [r for r in rows if not r["text_reject"] and r["split"] in ("train", "validation")
            and r["id"] not in used and r["id"] not in ev]
    assert not any(r["speaker"] in ev_spk for r in free), "eval speaker in candidate pool"
    rng = random.Random(SEED)
    # dev: validation-split speakers, sampled per language
    dev_ids = set()
    for L, target in DEV_H.items():
        by_spk = collections.defaultdict(list)
        for r in free:
            if r["split"] == "validation" and T[r["cls"]] == L:
                by_spk[r["speaker"]].append(r)
        spks = sorted(by_spk)
        rng.shuffle(spks)
        h = 0.0
        for s in spks:
            if h >= target:
                break
            rs = sorted(by_spk[s], key=lambda r: r["id"])
            rng.shuffle(rs)
            sec = 0.0
            for r in rs:
                if sec + r["dur"] > DEV_SPK_CAP_S:
                    continue
                sec += r["dur"]; h += r["dur"] / 3600
                dev_ids.add(r["id"])
    dev_spk = {meta[i]["speaker"] for i in dev_ids}
    out, summ = [], collections.defaultdict(lambda: collections.Counter())
    spk = collections.defaultdict(set)
    for r in free:
        L = T[r["cls"]]
        if r["speaker"] in dev_spk:
            role = "dev" if r["id"] in dev_ids else None  # dev speakers' other clips are left out (speaker-disjoint)
        else:
            role = "train"
        if role is None:
            summ[f"skipped_dev_speaker|{L}"]["hours"] += r["dur"] / 3600
            continue
        out.append({"id": r["id"], "role": role, "language": L, "source": f"vaani_{L}",
                    "group": f"vaani-spk:{r['speaker']}", "folder": r["folder"], "split": r["split"],
                    "file": r["file"], "row_group": r["row_group"], "row": r["row"], "audio_path": r["audio_path"],
                    "dur": r["dur"], "text": r["text"], "raw_text": r["raw_transcript"], "gender": r["gender"],
                    "state": r["state"], "district": r["district"]})
        k = f"{role}|{r['split']}|{L}"
        summ[k]["hours"] += r["dur"] / 3600; summ[k]["clips"] += 1
        spk[k].add(r["speaker"])
    out.sort(key=lambda x: (x["folder"], x["file"], x["row_group"], x["row"]))
    with open(dst, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # checks
    tr_spk = {x["group"] for x in out if x["role"] == "train"}
    dv_spk = {x["group"] for x in out if x["role"] == "dev"}
    s = {k: {"hours": round(v["hours"], 2), "clips": v["clips"], "speakers": len(spk[k])} for k, v in sorted(summ.items())}
    s["checks"] = {"test_split_rows": sum(x["split"] == "test" for x in out),
                   "overlap_with_training": sum(x["id"] in used for x in out),
                   "overlap_with_v3_eval_vaani": sum(x["id"] in ev for x in out),
                   "eval_speakers_in_selection": len({x["group"][10:] for x in out} & ev_spk),
                   "dev_speakers_in_train": len(tr_spk & dv_spk)}
    s["row_groups_to_read"] = len({(x["folder"], x["file"], x["row_group"]) for x in out})
    s["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
    (OUT / "vaani_select_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    assert all(v == 0 for v in s["checks"].values()), s["checks"]


if __name__ == "__main__":
    main()
