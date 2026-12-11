"""Phase 2: compute dataset-audit statistics (spec section 4.2) from manifests and splits.

Reads data/manifests/<source>.jsonl and data/splits/*.jsonl; writes
experiments/phase2_audit/audit_stats.json and prints a readable summary.

Usage: .venv/Scripts/python scripts/phase2_audit_stats.py
"""
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import script_of  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
DUR_BINS = [0, 0.5, 1, 2, 5, 10, 15, 20, 30, 60, 1e9]


def q(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(p * len(s)))], 3)


def source_stats(rows):
    ok = [r for r in rows if "decode_error" not in r]
    durs = [r["duration"] for r in ok]
    st = {
        "clips": len(rows),
        "decode_errors": len(rows) - len(ok),
        "hours": round(sum(durs) / 3600, 3),
        "by_source_split": {},
        "duration_s": {"min": q(durs, 0), "p05": q(durs, .05), "median": q(durs, .5),
                       "p95": q(durs, .95), "max": q(durs, 1)},
        "duration_histogram": {},
        "audio_format": Counter(f"{r['sr']}Hz/{r['channels']}ch/{r['format']}/{r['subtype']}"
                                for r in ok),
        "empty_text": sum(1 for r in rows if not r["text_key"]),
        "near_silent_lt_-55dBFS": sum(1 for r in ok if r["rms_dbfs"] < -55),
        "quiet_lt_-40dBFS": sum(1 for r in ok if r["rms_dbfs"] < -40),
        "clipped_gt_0.1pct_samples": sum(1 for r in ok if r["clip_frac"] > 0.001),
        "clipped_gt_1pct_samples": sum(1 for r in ok if r["clip_frac"] > 0.01),
        "rms_dbfs": {"p05": q([r["rms_dbfs"] for r in ok], .05),
                     "median": q([r["rms_dbfs"] for r in ok], .5)},
    }
    for i in range(len(DUR_BINS) - 1):
        lo, hi = DUR_BINS[i], DUR_BINS[i + 1]
        st["duration_histogram"][f"{lo}-{hi if hi < 1e9 else 'inf'}s"] = sum(
            1 for d in durs if lo <= d < hi)
    by = defaultdict(lambda: {"clips": 0, "hours": 0.0, "groups": set()})
    for r in ok:
        b = by[r["source_split"]]
        b["clips"] += 1
        b["hours"] += r["duration"] / 3600
        b["groups"].add(r["group"])
    st["by_source_split"] = {k: {"clips": v["clips"], "hours": round(v["hours"], 3),
                                 "groups": len(v["groups"] - {None})} for k, v in by.items()}
    # duplicates
    a = Counter(r["audio_sha1"] for r in ok)
    t = Counter(r["text_key"] for r in rows if len(r["text_key"]) >= 25)
    st["exact_duplicate_audio_clips"] = sum(c - 1 for c in a.values() if c > 1)
    st["repeated_long_transcripts"] = sum(c - 1 for c in t.values() if c > 1)
    st["most_repeated_transcripts"] = [(k[:80], c) for k, c in t.most_common(5) if c > 1]
    # characters (raw text, NFC)
    chars = Counter()
    for r in rows:
        chars.update(unicodedata.normalize("NFC", r["text"]))
    by_script = Counter()
    for ch, c in chars.items():
        by_script[script_of(ch)] += c
    st["char_counts_by_script"] = dict(by_script)
    st["distinct_chars"] = len(chars)
    st["non_letter_symbols"] = {f"U+{ord(ch):04X} {unicodedata.name(ch, '?')} '{ch}'": c
                                for ch, c in chars.most_common()
                                if script_of(ch) in ("symbol", "other_letter")}
    st["nfc_changed_texts"] = sum(1 for r in rows if unicodedata.normalize("NFC", r["text"]) != r["text"])
    # words per second sanity (audio/transcript mismatch indicator)
    wps = [len(r["text"].split()) / r["duration"] for r in ok if r["duration"] > 0]
    st["words_per_sec"] = {"p01": q(wps, .01), "median": q(wps, .5), "p99": q(wps, .99)}
    st["suspect_mismatch_wps_gt6_or_lt0.3"] = sum(1 for w in wps if w > 6 or w < 0.3)
    return st


def main():
    out = {"sources": {}, "splits": None}
    for key in CFG["sources"]:
        p = ROOT / CFG["manifests_dir"] / f"{key}.jsonl"
        if p.exists():
            rows = [json.loads(line) for line in open(p, encoding="utf-8")]
            out["sources"][key] = source_stats(rows)
    sp = ROOT / CFG["splits_dir"] / "split_summary.json"
    if sp.exists():
        out["splits"] = json.load(open(sp, encoding="utf-8"))
        # speaker/group overlap across final splits
        groups = {}
        for s in ("train", "val", "test"):
            f = ROOT / CFG["splits_dir"] / f"{s}.jsonl"
            groups[s] = {json.loads(l)["group"] for l in open(f, encoding="utf-8")} - {None}
        out["final_group_overlap"] = {
            "train&val": len(groups["train"] & groups["val"]),
            "train&test": len(groups["train"] & groups["test"]),
            "val&test": len(groups["val"] & groups["test"])}
    d = ROOT / "experiments/phase2_audit"
    d.mkdir(parents=True, exist_ok=True)
    (d / "audit_stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=dict),
                                        encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=dict))


if __name__ == "__main__":
    main()
