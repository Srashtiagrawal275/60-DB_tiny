"""Report-only quality stats for a CV selection dir (no export, no filtering). Usage: python cv_quality_stats.py DIR OUT_JSONL"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_review_export as E

src, out = Path(sys.argv[1]), Path(sys.argv[2])
assert not out.exists(), out
tok = E.Tokenizer.load(E.ROOT / "tokenizers/cp_test4_v1.json")
rows = list(csv.DictReader(open(src / "selected.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
Q = []
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        x, _ = E.load16(src / "clips" / r["path"])
        snr, act, _, dsil, _ = E.score(x)
        t = E.normalize_for_asr(r["sentence"]); ids = tok.encode(t); dur = len(x) / 16000
        need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
        q = {"path": r["path"], "client_id": r["client_id"], "gender": r["gender"], "age": r["age"], "dur": dur,
             "snr_db": snr, "active_frac": act, "dsil_frac": dsil,
             "clip_frac": float((np.abs(x.astype(np.int32)) >= 32735).mean()),
             "cps": len(t.replace(" ", "")) / max(dur * act, 0.1), "fpl": E.frames(len(x)) / max(need, 1),
             "unk": ids.count(1), "digits": any(c.isdigit() for c in t), **(E.edges(x) or {"starts_mid_speech": "no_speech", "ends_mid_speech": "no_speech", "lead_speech_s": None, "trail_speech_s": None})}
        q["ps_rule_flags"] = E.ps_rule_flags(q); Q.append(q); f.write(json.dumps(q) + "\n")
spk_g = {q["client_id"]: q["gender"] or "unknown" for q in Q}
hrs_g = defaultdict(float)
for q in Q: hrs_g[q["gender"] or "unknown"] += q["dur"] / 3600
pct = lambda fn: round(100 * sum(map(fn, Q)) / len(Q), 1)
med = lambda k: round(float(np.median([q[k] for q in Q if q[k] is not None])), 2)
print(json.dumps({"clips": len(Q), "hours": round(sum(q["dur"] for q in Q) / 3600, 3), "speakers": len(spk_g),
  "speakers_by_gender": dict(Counter(spk_g.values())), "hours_by_gender": {k: round(v, 3) for k, v in hrs_g.items()},
  "age_clips": dict(Counter(q["age"] or "unknown" for q in Q).most_common()),
  "median": {k: med(k) for k in ("snr_db", "active_frac", "cps", "fpl", "lead_speech_s", "trail_speech_s", "dur")},
  "snr_p10": round(float(np.percentile([q["snr_db"] for q in Q], 10)), 1),
  "pct_snr_lt_20": pct(lambda q: q["snr_db"] < 20), "pct_clipping": pct(lambda q: q["clip_frac"] > 0.001),
  "pct_starts_mid": pct(lambda q: q["starts_mid_speech"] == "yes"), "pct_ends_mid": pct(lambda q: q["ends_mid_speech"] == "yes"),
  "pct_no_speech": pct(lambda q: q["starts_mid_speech"] == "no_speech"), "pct_unk": pct(lambda q: q["unk"] > 0),
  "pct_digits": pct(lambda q: q["digits"]), "pct_ctc_tight": pct(lambda q: q["fpl"] < 1.3),
  "ps_rule_flags_info": dict(Counter(x for q in Q for x in q["ps_rule_flags"]).most_common())}, indent=1))
