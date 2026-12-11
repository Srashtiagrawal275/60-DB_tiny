"""E1 data: 40-clip overfit set (from v1_train) + 60-clip held-out set (from v1_val) + WAV export.

Selection rules (seed 1234, approved 2026-12-07):
  * 3-8 s, >= 3 words, no tag words (unintelligible/noise/...), every character in Test 4's codepoint
    vocabulary, >= 1.5x the frames a CTC alignment needs (4x subsampling, repeats counted)
  * overfit40: transcript unique in all of v1_train; at most one clip per speaker/recording group;
    hi 13 (IndicVoices 5, Kathbath 4, Shrutilipi 4), en 13 (NPTEL 7, People's Speech 6), hi-en 14 (MUCS);
    hi-en clips must contain both Devanagari and Latin; 4 transcripts flagged by eye are excluded
  * heldout60: from v1_val (never trained on), 20 per language, transcript not present in v1_train,
    clips spread over groups (v1_val has only 6 en recordings and 5 hi-en speakers: <= 4 per group),
    same quality rules
Writes packed sets <data_root>/packed/v1_e1_overfit40.* and v1_e1_heldout60.* (new files; v1_train / v1_val
are only read) and exports/e1_overfit40/ (WAV + manifest.csv/jsonl + audio_checks).
Usage: .venv310gpu/Scripts/python scripts/e1_make_sets.py
"""
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.tokenizer import Tokenizer  # noqa: E402

SR = 16000
TAGS = {"unintelligible", "noise", "music", "laughter", "inaudible", "silence"}
FLAG = ["और fi ifelse", "o सेलेक्ट करेंकार्बन", "इसको class definitionrb", "here to night and then go"]
PLAN = {"hi_indicvoices": 5, "hi_kathbath": 4, "hi_shrutilipi_v1": 4, "en_nptel": 7,
        "en_peoples_speech_v1": 6, "hien_mucs_v1": 14}
TEST4_TOK = ROOT / "experiments/hybrid_smoke/stage1_test4_v1_lr2p5e-4/tokenizer.json"


def quality_ok(it, tok):
    t, s = it["text"], it["n"] / SR
    if not (3 <= s <= 8) or any(t.startswith(f) for f in FLAG):
        return False
    w = t.split()
    if len(w) < 3 or TAGS & set(w) or any(ch not in tok.stoi for ch in t):
        return False
    need = len(t) + sum(a == b for a, b in zip(t, t[1:]))
    frames = (it["n"] - 400) // 160 + 1
    out = ((frames - 1) // 2 + 1 - 1) // 2 + 1
    if out < 1.5 * need:
        return False
    if it["language"] == "hi-en" and not (re.search("[a-z]", t) and re.search("[ऀ-ॿ]", t)):
        return False
    return True


def pick(pool, k, rng, spread=False):
    """One clip per group; with spread=True at most ceil(k / n_groups) per group (val sets with few groups)."""
    rng.shuffle(pool)
    cap = -(-k // len({it["group"] for it in pool})) if spread else 1
    groups, out = Counter(), []
    for it in pool:
        if groups[it["group"]] >= cap:
            continue
        groups[it["group"]] += 1
        out.append(it)
        if len(out) == k:
            break
    assert len(out) == k, f"only {len(out)} of {k}"
    return out


def write_packed(d, name, src_name, items):
    pcm = np.memmap(d / f"{src_name}.pcm", dtype="<i2", mode="r")
    assert not (d / f"{name}.pcm").exists(), f"{name} exists; refusing to overwrite"
    off = 0
    with open(d / f"{name}.pcm", "wb") as fp, open(d / f"{name}.jsonl", "w", encoding="utf-8") as fi:
        for it in items:
            x = np.asarray(pcm[it["offset"]: it["offset"] + it["n"]])
            fp.write(x.tobytes())
            fi.write(json.dumps({**it, "offset": off, "source_set": src_name, "source_offset": it["offset"]},
                                ensure_ascii=False) + "\n")
            off += it["n"]
    meta = {"name": name, "from": src_name, "clips": len(items), "hours": round(off / SR / 3600, 4),
            "sample_rate": SR, "dtype": "int16 little-endian", "text_normalization": "tn-v1",
            "selection": "scripts/e1_make_sets.py"}
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def audio_check(x):
    f = x.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(f ** 2)) + 1e-12)
    frames = f[: len(f) // 400 * 400].reshape(-1, 400)
    fr_db = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-12)
    return {"rms_dbfs": round(20 * np.log10(rms), 1), "peak": round(float(np.abs(f).max()), 3),
            "clipped_pct": round(100 * float(np.mean(np.abs(x) >= 32767)), 3),
            "quiet_frames_pct": round(100 * float(np.mean(fr_db < fr_db.max() - 40)), 1),
            "finite": bool(np.isfinite(f).all())}


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    d = Path(cfg["data_root"]) / "packed"
    tok = Tokenizer.load(TEST4_TOK)
    train = [json.loads(line) for line in open(d / "v1_train.jsonl", encoding="utf-8")]
    val = [json.loads(line) for line in open(d / "v1_val.jsonl", encoding="utf-8")]
    tc = Counter(it["text"] for it in train)

    rng = random.Random(1234)
    over = []
    for src, k in PLAN.items():
        over += pick([it for it in train if it["source"] == src and tc[it["text"]] == 1 and quality_ok(it, tok)],
                     k, rng)
    rng = random.Random(1234)
    held = []
    for lang in ("en", "hi", "hi-en"):
        held += pick([it for it in val if it["language"] == lang and it["text"] not in tc and quality_ok(it, tok)],
                     20, rng, spread=True)
    assert len({it["text"] for it in over}) == 40 and len({it["text"] for it in held}) == 60
    assert not {it["id"] for it in over} & {it["id"] for it in held}

    write_packed(d, "v1_e1_overfit40", "v1_train", over)
    write_packed(d, "v1_e1_heldout60", "v1_val", held)

    ex = ROOT / "exports/e1_overfit40"
    ex.mkdir(parents=True, exist_ok=False)
    pcm = np.memmap(d / "v1_train.pcm", dtype="<i2", mode="r")
    rows = []
    for k, it in enumerate(over, 1):
        x = np.asarray(pcm[it["offset"]: it["offset"] + it["n"]])
        fn = f"{k:02d}_{it['language']}_{it['source']}.wav"
        sf.write(ex / fn, x, SR, subtype="PCM_16")
        rows.append({"file": fn, "language": it["language"], "source": it["source"],
                     "duration_s": round(it["n"] / SR, 2), "transcript": it["text"], "raw_text": it["raw_text"],
                     "id": it["id"], "group": it["group"], **audio_check(x)})
    with open(ex / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (ex / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                       encoding="utf-8")
    print(json.dumps({"overfit40": Counter(it["language"] for it in over),
                      "overfit40_sec": round(sum(it["n"] for it in over) / SR, 1),
                      "heldout60": Counter(it["language"] for it in held),
                      "heldout60_sec": round(sum(it["n"] for it in held) / SR, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
