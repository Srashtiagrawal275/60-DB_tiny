"""E1 data, version b (2026-12-07): no IndicVoices and no People's Speech clips.

Owner review of exports/e1_overfit40: IndicVoices audio "not so good", People's Speech "too noisy, voice not
proper". Version a (v1_e1_overfit40 / v1_e1_heldout60 / exports/e1_overfit40) is kept unchanged.

overfit40b (from v1_train): keeps the 29 version-a clips from Kathbath, Shrutilipi, NPTEL, MUCS and adds
replacements by the same quality rules (scripts/e1_make_sets.py), at most one clip per group, seed 1234:
    hi 13 = Kathbath 8 + Shrutilipi 5 (Shrutilipi has only 5 shard groups); en 13 = NPTEL; hi-en 14 = MUCS.
heldout60b: v1_val's Hindi and English parts are IndicVoices / People's Speech only, so:
    hi 20 = Kathbath train clips from groups NOT in overfit40b (one per group)
    en 20 = NPTEL train clips from courses NOT in overfit40b (spread, <= 5 per course)
    hi-en 20 = the same MUCS v1_val clips as heldout60 (version a)
  These hi/en clips are held out from E1 (which trains on 40 clips only) but they ARE in v1_train.
Writes v1_e1_overfit40b.*, v1_e1_heldout60b.* (new) and exports/e1_overfit40b/.
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from e1_make_sets import SR, TEST4_TOK, audio_check, quality_ok, write_packed  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

DROP = {"hi_indicvoices", "en_peoples_speech_v1", "en_peoples_speech"}
TARGET = {"hi_kathbath": 8, "hi_shrutilipi_v1": 5, "en_nptel": 13, "hien_mucs_v1": 14}


def pick(pool, k, rng, used_groups, cap=1):
    rng.shuffle(pool)
    cnt, out = Counter(), []
    for it in pool:
        if it["group"] in used_groups or cnt[it["group"]] >= cap:
            continue
        cnt[it["group"]] += 1
        out.append(it)
        if len(out) == k:
            break
    assert len(out) == k, f"only {len(out)} of {k}"
    return out


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    d = Path(cfg["data_root"]) / "packed"
    tok = Tokenizer.load(TEST4_TOK)
    train = [json.loads(line) for line in open(d / "v1_train.jsonl", encoding="utf-8")]
    tc = Counter(it["text"] for it in train)
    old = [json.loads(line) for line in open(d / "v1_e1_overfit40.jsonl", encoding="utf-8")]
    old_held = [json.loads(line) for line in open(d / "v1_e1_heldout60.jsonl", encoding="utf-8")]
    by_id = {it["id"]: it for it in train}
    keep = [by_id[it["id"]] for it in old if it["source"] not in DROP]      # original offsets in v1_train

    rng = random.Random(1234)
    over = list(keep)
    for src, k in TARGET.items():
        have = [it for it in over if it["source"] == src]
        need = k - len(have)
        if need > 0:
            used = {it["group"] for it in have}
            ids = {it["id"] for it in over}
            pool = [it for it in train if it["source"] == src and it["id"] not in ids and tc[it["text"]] == 1
                    and quality_ok(it, tok)]
            over += pick(pool, need, rng, used)
    order = list(TARGET)
    over.sort(key=lambda it: (order.index(it["source"]), it["id"] not in {x["id"] for x in keep}))
    assert len(over) == 40 and len({it["text"] for it in over}) == 40
    assert not any(it["source"] in DROP for it in over)

    rng = random.Random(1234)
    used = {it["group"] for it in over}
    ids = {it["id"] for it in over}
    texts = {it["text"] for it in over}
    pool_hi = [it for it in train if it["source"] == "hi_kathbath" and it["id"] not in ids
               and it["text"] not in texts and quality_ok(it, tok)]
    pool_en = [it for it in train if it["source"] == "en_nptel" and it["id"] not in ids
               and it["text"] not in texts and quality_ok(it, tok)]
    n_courses = len({it["group"] for it in pool_en} - used)
    held = (pick(pool_hi, 20, rng, used)
            + pick(pool_en, 20, rng, used, cap=-(-20 // max(n_courses, 1)))
            + [it for it in old_held if it["language"] == "hi-en"])
    assert len(held) == 60 and not ({it["id"] for it in held} & ids)

    write_packed(d, "v1_e1_overfit40b", "v1_train", over)
    # held-out mixes v1_train (hi, en) and v1_val (hi-en) clips: write from each source set
    held_tr = [it for it in held if it["language"] != "hi-en"]
    held_va = [it for it in held if it["language"] == "hi-en"]
    val_by_id = {json.loads(line)["id"]: json.loads(line) for line in open(d / "v1_val.jsonl", encoding="utf-8")}
    held_va = [val_by_id[it["id"]] for it in held_va]                       # original v1_val offsets
    write_packed(d, "_tmp_held_tr", "v1_train", held_tr)
    write_packed(d, "_tmp_held_va", "v1_val", held_va)
    with open(d / "v1_e1_heldout60b.pcm", "wb") as fp, open(d / "v1_e1_heldout60b.jsonl", "w",
                                                           encoding="utf-8") as fi:
        off = 0
        for part in ("_tmp_held_tr", "_tmp_held_va"):
            fp.write((d / f"{part}.pcm").read_bytes())
            for line in open(d / f"{part}.jsonl", encoding="utf-8"):
                it = json.loads(line)
                it["offset"] += off
                fi.write(json.dumps(it, ensure_ascii=False) + "\n")
            off += (d / f"{part}.pcm").stat().st_size // 2
    for part in ("_tmp_held_tr", "_tmp_held_va"):
        for ext in (".pcm", ".jsonl", ".meta.json"):
            (d / f"{part}{ext}").unlink()
    (d / "v1_e1_heldout60b.meta.json").write_text(json.dumps(
        {"name": "v1_e1_heldout60b", "clips": 60, "hours": round(off / SR / 3600, 4), "sample_rate": SR,
         "dtype": "int16 little-endian", "text_normalization": "tn-v1", "selection": "scripts/e1_make_sets_b.py",
         "note": "hi = Kathbath train, en = NPTEL train (groups not in overfit40b), hi-en = MUCS v1_val"},
        indent=1), encoding="utf-8")

    ex = ROOT / "exports/e1_overfit40b"
    ex.mkdir(parents=True, exist_ok=False)
    pcm = np.memmap(d / "v1_train.pcm", dtype="<i2", mode="r")
    keep_ids = {it["id"] for it in keep}
    rows = []
    for k, it in enumerate(over, 1):
        x = np.asarray(pcm[it["offset"]: it["offset"] + it["n"]])
        fn = f"{k:02d}_{it['language']}_{it['source']}.wav"
        sf.write(ex / fn, x, SR, subtype="PCM_16")
        rows.append({"file": fn, "language": it["language"], "source": it["source"],
                     "duration_s": round(it["n"] / SR, 2), "transcript": it["text"], "raw_text": it["raw_text"],
                     "id": it["id"], "group": it["group"],
                     "status": "kept from version a" if it["id"] in keep_ids else "NEW (replacement)",
                     **audio_check(x)})
    with open(ex / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ex / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                       encoding="utf-8")
    print(json.dumps({"overfit40b": Counter(it["source"] for it in over), "kept": len(keep),
                      "new": 40 - len(keep), "sec": round(sum(it["n"] for it in over) / SR, 1),
                      "heldout60b": Counter(it["source"] for it in held)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
