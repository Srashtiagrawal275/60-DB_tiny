"""Build the fit-test subset for the architecture comparison (new index-only list; nothing overwritten).

From v3_gate_train (training data only): clips 2-12 s, 20 minutes per language (hi / hi-en / en),
each language's minutes split across its sources in proportion to that source's hours in
v3_gate_train, at most 2 clips per speaker group. Seeded. Writes
D:/STT-60db-data/packed/arch_fit_v1.jsonl (+ .meta.json) and refuses to overwrite.
The fit test trains AND evaluates on exactly these clips with augmentation off: it measures
whether an architecture + recipe can fit (memorise) real speech, not generalisation.
"""
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

PACKED = Path("D:/STT-60db-data/packed")
SRC, NAME = "v3_gate_train", "arch_fit_v1"
SEED, MIN_S, MAX_S, MIN_PER_LANG, PER_GROUP = 20261214, 2.0, 12.0, 20.0, 2


def main():
    out = PACKED / f"{NAME}.jsonl"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    items = [json.loads(line) for line in open(PACKED / f"{SRC}.jsonl", encoding="utf-8")]
    src_hours = collections.defaultdict(float)
    for it in items:
        src_hours[(it["language"], it["source"])] += it["n"] / 16000 / 3600
    rng = random.Random(SEED)
    pool = [it for it in items if MIN_S <= it["n"] / 16000 <= MAX_S and it["text"].strip()]
    rng.shuffle(pool)
    chosen, per_group = [], collections.Counter()
    for lang in ("hi", "hi-en", "en"):
        srcs = {s: h for (L, s), h in src_hours.items() if L == lang}
        tot = sum(srcs.values())
        for s, h in sorted(srcs.items()):
            budget, got = MIN_PER_LANG * 60 * h / tot, 0.0
            for it in pool:
                if it["language"] != lang or it["source"] != s or per_group[it["group"]] >= PER_GROUP:
                    continue
                if got >= budget:
                    break
                chosen.append(it)
                per_group[it["group"]] += 1
                got += it["n"] / 16000
    chosen.sort(key=lambda it: it["id"])
    with open(out, "w", encoding="utf-8") as f:
        for it in chosen:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summ = collections.defaultdict(lambda: [0, 0.0])
    for it in chosen:
        summ[f"{it['language']}/{it['source']}"][0] += 1
        summ[f"{it['language']}/{it['source']}"][1] += it["n"] / 16000 / 60
    meta = {"source_list": SRC, "seed": SEED, "clip_seconds": [MIN_S, MAX_S], "minutes_per_language": MIN_PER_LANG,
            "max_clips_per_group": PER_GROUP, "clips": len(chosen),
            "minutes": round(sum(it["n"] for it in chosen) / 16000 / 60, 2),
            "groups": len({it["group"] for it in chosen}),
            "by_language_source": {k: {"clips": v[0], "minutes": round(v[1], 2)} for k, v in sorted(summ.items())},
            "sha256_jsonl": hashlib.sha256(out.read_bytes()).hexdigest(),
            "source_sha256_jsonl": hashlib.sha256((PACKED / f"{SRC}.jsonl").read_bytes()).hexdigest()}
    (PACKED / f"{NAME}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
