"""Build the V2 training pool, the gate-experiment training subset and the NISP English monitor set (2026-12-11).

Index-only manifests (no audio copied): each item keeps its audio location in "pcm_set" - a name for sets in
D:/STT-60db-data/packed, an absolute path for the new sets in C:/STT-60db-data-c/packed (verified to work:
scripts/xdrive_check.py). Writes only NEW files into D:/STT-60db-data/packed (refuses to overwrite) plus
experiments/v2/mix_report.json. Nothing is trained.

Rules applied to EVERY source (same for all languages, so no source is treated differently):
  R1 no digits in the transcript (audio says words; digits cannot be aligned)    R2 no unknown token
  R3 1-20 s                                     R4 transcript not identical to any evaluation transcript
  R5 speaker/group not in any evaluation set    R6 at most 3 copies of a sentence (MUCS: 2, as proposed)
Source selection (docs/V2_FIX_PLAN.md):
  hi : IndicVoices clean v2 (owner-approved subset), Kathbath + Shrutilipi v1 (clean pool), CV 27 Hindi extra
  hien: MUCS (clean pool)
  en : NPTEL <= 45 min per course, CV 27 India v2 train part, CV 21 India (20-min speaker cap), NISP English
       (train split + 104 of 134 test-split speakers; 30 test-split speakers stratified by L1 = monitor set)
People's Speech: excluded (edge review never completed). Svarah, Lahaja, all test sets: never trained.
"""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.tokenizer import Tokenizer  # noqa: E402

PD = Path("D:/STT-60db-data/packed")
PC = "C:/STT-60db-data-c/packed"
SR = 16000
tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
GATE_HOURS = 40.0
OUT_NAMES = ["v2_pool", "v2_gate_train", "v2_mon_nisp_en"]
for n in OUT_NAMES:
    assert not (PD / f"{n}.jsonl").exists(), f"{n} exists; refusing to overwrite"


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def with_set(items, pcm_set):
    return [{**it, "pcm_set": it.get("pcm_set", pcm_set)} for it in items]


# ---------------- evaluation sets: speakers/groups and transcripts that must never be trained on ----------------
EVAL = ["v1_val", "v1_val_clean", "v1_test_svarah", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs", "v1_test_pilot",
        "v1_cv27_india_dev", "v1_cv27_hi_test", "pilot_v2_val", "v1_e1_heldout60", "v1_e1_heldout60b"]
# v1_e1_heldout60/60b are 60-clip E1 diagnostic sets drawn clip-wise from training speakers (not speaker-disjoint
# tests): exclude their exact clips and transcripts, not their speakers (else 20 Kathbath speakers / 16.7 h are lost).
CLIPWISE = {"v1_e1_heldout60", "v1_e1_heldout60b"}
eval_groups, eval_text, eval_ids = set(), set(), set()
for n in EVAL:
    for d in load(PD / f"{n}.jsonl"):
        eval_text.add(d["text"]); eval_ids.add(d["id"])
        if n not in CLIPWISE: eval_groups.add(d["group"])

# ---------------- sources ----------------
pool_v1 = load(PD / "v1_clean_pool.jsonl")
src = {
    "hi_indicvoices": load(PD / "v1_hi_iv_clean_v2.jsonl"),
    "hi_kathbath": [d for d in pool_v1 if d["source"] == "hi_kathbath"],
    "hi_shrutilipi_v1": [d for d in pool_v1 if d["source"] == "hi_shrutilipi_v1"],
    "hi_cv27": with_set(load(f"{PC}/v2_hi_cv27_extra.jsonl"), f"{PC}/v2_hi_cv27_extra"),
    "hien_mucs_v1": [d for d in pool_v1 if d["source"] == "hien_mucs_v1"],
    "en_nptel": [d for d in pool_v1 if d["source"] == "en_nptel"],
    "en_cv27_india": with_set([d for d in load(PD / "v1_cv27_india_v2.jsonl") if d.get("cv_part") == "train"], "v1_cv27_india_v2"),
    "en_cv21_india": with_set(load(f"{PC}/v2_en_cv21_india.jsonl"), f"{PC}/v2_en_cv21_india"),
    "en_nisp": with_set(load(f"{PC}/v2_en_nisp.jsonl"), f"{PC}/v2_en_nisp"),
}
for k, v in src.items():
    assert all("pcm_set" in d for d in v), f"{k}: item without pcm_set"

# CV 21 vs CV 27 duplicates (same Mozilla clip file): keep the CV 27 copy (already reviewed/used in D6/D8a)
cv27_files = {d["id"].split(":", 1)[1] for d in src["en_cv27_india"]}
dup = [d for d in src["en_cv21_india"] if d["id"].split(":", 1)[1] in cv27_files]
src["en_cv21_india"] = [d for d in src["en_cv21_india"] if d["id"].split(":", 1)[1] not in cv27_files]

# NPTEL: <= 45 min per course, seeded
rnd = random.Random(0)
nptel = src["en_nptel"][:]; rnd.shuffle(nptel)
used = defaultdict(float); keep = []
for d in nptel:
    s = d["n"] / SR
    if used[d["group"]] + s <= 2700: used[d["group"]] += s; keep.append(d)
src["en_nptel"] = keep

# NISP: monitor = 30 test-split speakers stratified by L1 group (prefix Hin/Kan/Mal/Tam/Tel), 6 each
nisp_test_spk = sorted({d["group"] for d in src["en_nisp"] if d["nisp_split"] == "test"})
by_l1 = defaultdict(list)
for g in nisp_test_spk: by_l1[g.split(":")[1][:3]].append(g)
mon_spk = set()
for l1, gs in sorted(by_l1.items()):
    random.Random(1).shuffle(gs); mon_spk |= set(gs[:6])
mon_items = [d for d in src["en_nisp"] if d["group"] in mon_spk]
src["en_nisp"] = [d for d in src["en_nisp"] if d["group"] not in mon_spk]

# ---------------- rules R1-R6 ----------------
report = {"rules": {}, "sources": {}}
reasons = defaultdict(Counter)
def rule(d):
    t = d["text"]; s = d["n"] / SR
    if any(c.isdigit() for c in t): return "R1_digits"
    if 1 in tok.encode(t) or not t.strip(): return "R2_unknown_or_empty"
    if not 1.0 <= s <= 20.0: return "R3_duration"
    if t in eval_text or d["id"] in eval_ids: return "R4_eval_transcript"
    if d["group"] in eval_groups: return "R5_eval_speaker"
    return None
pool = []
for k, items in src.items():
    ok = []
    for d in items:
        r = rule(d)
        if r: reasons[k][r] += 1
        else: ok.append(d)
    cap = 2 if k == "hien_mucs_v1" else 3
    rnd2 = random.Random(2); rnd2.shuffle(ok)
    seen = Counter(); kept = []
    for d in ok:
        if seen[d["text"]] < cap: seen[d["text"]] += 1; kept.append(d)
        else: reasons[k]["R6_repeat_cap"] += 1
    pool += kept
    report["sources"][k] = {"language": Counter(d["language"] for d in kept).most_common(1)[0][0] if kept else None,
                            "clips": len(kept), "hours": round(sum(d["n"] for d in kept) / SR / 3600, 2),
                            "groups": len({d["group"] for d in kept}), "dropped": dict(reasons[k])}
report["cv21_dropped_as_cv27_duplicates"] = len(dup)

# monitor set: drop sentences that occur in training, and the usual R1-R3
train_text = {d["text"] for d in pool}
mon = [d for d in mon_items if not rule(d) and d["text"] not in train_text]
report["monitor_nisp_en"] = {"clips": len(mon), "hours": round(sum(d["n"] for d in mon) / SR / 3600, 2),
                             "speakers": len({d["group"] for d in mon}),
                             "l1_groups": dict(Counter(d["group"].split(":")[1][:3] for d in mon))}
# hard separation checks
assert not ({d["group"] for d in pool} & {d["group"] for d in mon}), "monitor speakers in training"
assert not ({d["group"] for d in pool} & eval_groups), "eval speakers in training"
assert len({d["id"] for d in pool}) == len(pool), "duplicate ids"

# per-language totals and English source shares
lang_h = Counter(); en_src = Counter()
for d in pool:
    lang_h[d["language"]] += d["n"] / SR / 3600
    if d["language"] == "en": en_src[d["source"]] += d["n"] / SR / 3600
report["pool_hours_by_language"] = {k: round(v, 2) for k, v in lang_h.items()}
report["pool_total_hours"] = round(sum(lang_h.values()), 2)
report["english_source_share"] = {k: round(v / sum(en_src.values()), 3) for k, v in en_src.items()}

# ---------------- gate subset: GATE_HOURS, every source in its pool proportion, seeded ----------------
total = sum(d["n"] for d in pool)
gate = []
by_src = defaultdict(list)
for d in pool: by_src[d["source"]].append(d)
for s, items in sorted(by_src.items()):
    random.Random(3).shuffle(items)
    target = sum(d["n"] for d in items) / total * GATE_HOURS * 3600 * SR
    acc = 0
    for d in items:
        if acc >= target: break
        gate.append(d); acc += d["n"]
report["gate_train"] = {"clips": len(gate), "hours": round(sum(d["n"] for d in gate) / SR / 3600, 2),
                        "by_source_hours": {s: round(sum(d["n"] for d in gate if d["source"] == s) / SR / 3600, 2) for s in by_src}}

for name, items in (("v2_pool", pool), ("v2_gate_train", gate), ("v2_mon_nisp_en", mon)):
    with open(PD / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for d in items: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (PD / f"{name}.meta.json").write_text(json.dumps({"name": name, "index_only": True, "clips": len(items),
        "hours": round(sum(d["n"] for d in items) / SR / 3600, 3), "script": "scripts/v2_build_mix.py",
        "pcm_sets": sorted({d["pcm_set"] for d in items})}, indent=1), encoding="utf-8")
(ROOT / "experiments/v2").mkdir(parents=True, exist_ok=True)
(ROOT / "experiments/v2/mix_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=1, ensure_ascii=False))
