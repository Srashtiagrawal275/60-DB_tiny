"""Investigation of HF Nishanth0408/commonvoice-indian_accent (CV v21 English, Indian accent), 2026-12-11.
Read-only on all inputs. Writes only into C:/STT-60db-data-c/raw/en_cv21_india_hf/: investigation.json, rows.tsv
(one row per clip: metadata, normalised text, every flag, final decision). Run with the system Python (pyarrow).

Checks: A totals; B provenance vs Mozilla's official CV 27.0 India rows (india_rows.tsv on D:); C accent tags;
D approved filters (exact India tag, up>=2, down==0, 1-15 s); E speaker separation from every test/dev set;
F transcripts (tn-v1 + curly-apostrophe fix as in D6, digits, characters outside a-z ' space, unknown tokens,
broken encoding) and sentence overlap with every evaluation transcript incl. Svarah; G repeated sentences;
H audio sample (decode, sample rate, channels, decoded vs metadata duration, clipping, silence, speaking rate);
I hours under per-speaker caps."""
import csv, hashlib, io, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import normalize_for_asr
from src.text.tokenizer import Tokenizer

D = Path("C:/STT-60db-data-c/raw/en_cv21_india_hf")
PK = Path("D:/STT-60db-data/packed")
INDIA = "India and South Asia (India, Pakistan, Sri Lanka)"
csv.field_size_limit(1 << 30)
tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
R = {}

# ---- A: metadata of every row (+ hash of the audio bytes) ----
rows = []
for f in sorted((D / "parquet").glob("*.parquet")):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g).to_pylist()
        for r in t:
            a = r.pop("audio")
            r["path"] = a["path"]; r["audio_sha1"] = hashlib.sha1(a["bytes"]).hexdigest(); r["audio_bytes"] = len(a["bytes"])
            r["file"] = f.name
            rows.append(r)
H = lambda rs: round(sum(r["duration_ms"] for r in rs) / 3.6e6, 2)  # noqa: E731
R["A_totals"] = {"rows": len(rows), "hours": H(rows), "speakers": len({r["client_id"] for r in rows}),
                 "duplicate_paths": len(rows) - len({r["path"] for r in rows}),
                 "duplicate_audio_bytes": len(rows) - len({r["audio_sha1"] for r in rows}),
                 "locale": dict(Counter(r["locale"] for r in rows)), "segment": dict(Counter(str(r["segment"]) for r in rows))}

# ---- B: provenance vs official CV 27.0 India rows ----
off = {r["path"]: r for r in csv.DictReader(open("D:/STT-60db-data/raw/en_cv27_india_v2/india_rows.tsv", encoding="utf-8"), delimiter="\t")}
inoff = [r for r in rows if r["path"] in off]
same = lambda r, o: (r["client_id"] == o["client_id"] and r["sentence"] == o["sentence"]  # noqa: E731
                     and int(r["duration_ms"]) == int(o["duration_ms"]))
R["B_provenance"] = {"official_cv27_exact_india_validated_rows": len(off),
                     "hf_rows_found_in_official": len(inoff),
                     "of_those_identical_speaker_sentence_duration": sum(same(r, off[r["path"]]) for r in inoff),
                     "votes_identical": sum(int(r["up_votes"]) == int(off[r["path"]]["up_votes"]) and
                                            int(r["down_votes"]) == int(off[r["path"]]["down_votes"]) for r in inoff),
                     "hf_exact_india_rows_not_in_official": sum(r["accents"] == INDIA and r["path"] not in off for r in rows),
                     "official_rows_missing_from_hf": len(set(off) - {r["path"] for r in rows})}

# ---- C: accents ----
acc = Counter(r["accents"] for r in rows)
R["C_accents"] = {"distinct_values": len(acc), "exact_india_rows": acc[INDIA], "exact_india_hours": H([r for r in rows if r["accents"] == INDIA]),
                  "top": acc.most_common(8)}

# ---- E: speakers / sentences of every evaluation set ----
def groups(name):
    p = PK / f"{name}.jsonl"
    return {json.loads(l)["group"] for l in open(p, encoding="utf-8")} if p.exists() else set()
def texts(name):
    p = PK / f"{name}.jsonl"
    return {json.loads(l)["text"] for l in open(p, encoding="utf-8")} if p.exists() else set()
spk = lambda gs: {g.split(":", 1)[1] for g in gs if g.startswith("cv-speaker:")}  # noqa: E731
cv_dev_spk = spk(groups("v1_cv27_india_dev"))
cv_hi_test_spk = spk(groups("v1_cv27_hi_test"))
cv_en_train_spk = spk(groups("v1_cv27_india_v2")) - cv_dev_spk
eval_sets = ["v1_val", "v1_val_clean", "v1_test_svarah", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs", "v1_test_pilot",
             "v1_cv27_india_dev", "v1_cv27_hi_test", "pilot_v2_val", "v1_e1_heldout60", "v1_e1_heldout60b"]
eval_text = set().union(*(texts(n) for n in eval_sets))

# ---- F: transcripts ----
def norm(s):
    return normalize_for_asr(s.replace("\u2019", "'").replace("\u2018", "'"))
for r in rows:
    raw = r["sentence"] or ""
    t = norm(raw)
    r["text"] = t
    r["f_digits"] = any(c.isdigit() for c in t)
    r["f_bad_chars"] = bool(re.search(r"[^a-z' ]", t))
    r["f_unk"] = tok.encode(t).count(1) > 0
    r["f_mojibake"] = bool(re.search("[\u00c2\u00c3\u00e2][\u0080-\u00bf\u20ac\u2122\u0153]|\ufffd", raw))
    r["f_empty"] = not t.strip()
    r["f_eval_text_overlap"] = t in eval_text
    r["f_dev_speaker"] = r["client_id"] in cv_dev_spk
    r["f_hi_test_speaker"] = r["client_id"] in cv_hi_test_spk
    r["f_prev_train_speaker"] = r["client_id"] in cv_en_train_spk

# ---- D: decision cascade (approved filters; nothing relaxed) ----
def decide(r):
    if r["accents"] != INDIA: return "accent_not_exact_india"
    if int(r["down_votes"]) != 0: return "down_votes>0"
    if int(r["up_votes"]) < 2: return "up_votes<2"
    if not 1000 <= int(r["duration_ms"]) <= 15000: return "duration"
    if r["f_dev_speaker"]: return "cv_dev_speaker"
    if r["f_mojibake"]: return "broken_encoding"
    if r["f_empty"] or r["f_digits"] or r["f_bad_chars"] or r["f_unk"]: return "text_digits_or_chars"
    if r["f_eval_text_overlap"]: return "sentence_in_eval_set"
    return "keep"
for r in rows: r["decision"] = decide(r)
dec = Counter(r["decision"] for r in rows)
keep = [r for r in rows if r["decision"] == "keep"]
R["D_cascade"] = {k: {"clips": v, "hours": H([r for r in rows if r["decision"] == k])} for k, v in dec.most_common()}
R["E_speakers"] = {"cv_en_dev_speakers": len(cv_dev_spk), "kept_rows_from_dev_speakers": sum(r["f_dev_speaker"] for r in keep),
                   "kept_speakers_also_in_cv_hindi_test": len({r["client_id"] for r in keep if r["f_hi_test_speaker"]}),
                   "kept_speakers_already_in_d6_d8a_cv_train": len({r["client_id"] for r in keep if r["f_prev_train_speaker"]}),
                   "eval_sets_checked_for_text_overlap": eval_sets, "eval_transcripts": len(eval_text)}
R["F_text_flags_all_rows"] = {k: sum(r[k] for r in rows) for k in ("f_digits", "f_bad_chars", "f_unk", "f_mojibake", "f_empty", "f_eval_text_overlap")}
bad_char_examples = Counter(c for r in rows if r["f_bad_chars"] for c in re.findall(r"[^a-z' ]", r["text"]))
R["F_bad_char_examples"] = bad_char_examples.most_common(15)

# ---- G: repeated sentences / speaker concentration in the kept set ----
sc = Counter(r["text"] for r in keep)
spc = Counter(r["client_id"] for r in keep)
R["G_repeats"] = {"kept_clips": len(keep), "distinct_sentences": len(sc), "max_repeats": sc.most_common(1)[0][1],
                  "sentences_read_3plus_times": sum(v >= 3 for v in sc.values()),
                  "speakers": len(spc), "top10_speaker_clip_share": round(sum(v for _, v in spc.most_common(10)) / len(keep), 3),
                  "speakers_with_1_clip": sum(v == 1 for v in spc.values())}

# ---- I: hours under per-speaker caps (clips in a seeded random order per speaker) ----
rnd = random.Random(0)
order = keep[:]; rnd.shuffle(order)
for cap in (600, 1200, 1800):
    used = defaultdict(float); n = 0; h = 0.0
    for r in order:
        d = r["duration_ms"] / 1000
        if used[r["client_id"]] + d <= cap: used[r["client_id"]] += d; n += 1; h += d
    R[f"I_cap_{cap//60}min"] = {"clips": n, "hours": round(h / 3600, 2), "speakers": len(used)}

# ---- H: audio sample (2,000 kept clips, seeded) ----
sample = {r["path"] for r in random.Random(1).sample(keep, 2000)}
st = []
for f in sorted((D / "parquet").glob("*.parquet")):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=["audio", "duration_ms", "sentence"]).to_pylist():
            if r["audio"]["path"] not in sample: continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            ch = x.shape[1]; x = x.mean(1)
            fr = max(1, int(0.02 * sr)); n = len(x) // fr
            e = 10 * np.log10(np.maximum((x[:n * fr].reshape(n, fr) ** 2).mean(1), 1e-12))
            act = e > e.max() - 35
            idx = np.flatnonzero(act)
            st.append({"sr": sr, "ch": ch, "dur_err_ms": abs(len(x) / sr * 1000 - r["duration_ms"]),
                       "clip": float((np.abs(x) > 0.999).mean()), "active": float(act.mean()),
                       "lead_s": float(idx[0] * fr / sr) if len(idx) else None, "trail_s": float((n - 1 - idx[-1]) * fr / sr) if len(idx) else None,
                       "snr_db": float(np.percentile(e, 95) - np.percentile(e, 10)),
                       "cps": len(norm(r["sentence"]).replace(" ", "")) / max(act.sum() * fr / sr, 0.1)})
q = lambda k, p: round(float(np.percentile([s[k] for s in st if s[k] is not None], p)), 3)  # noqa: E731
R["H_audio_sample"] = {"decoded": len(st), "sample_rates": dict(Counter(s["sr"] for s in st)), "channels": dict(Counter(s["ch"] for s in st)),
                       "dur_mismatch_gt_50ms": sum(s["dur_err_ms"] > 50 for s in st),
                       "clips_with_clipping_gt_0.1pct": sum(s["clip"] > 0.001 for s in st),
                       "active_frac_p10_p50": [q("active", 10), q("active", 50)],
                       "lead_silence_s_p50_p90": [q("lead_s", 50), q("lead_s", 90)], "trail_silence_s_p50_p90": [q("trail_s", 50), q("trail_s", 90)],
                       "dynamic_range_db_p10_p50": [q("snr_db", 10), q("snr_db", 50)],
                       "chars_per_s_p5_p50_p95": [q("cps", 5), q("cps", 50), q("cps", 95)],
                       "cps_outside_8_25": sum(not 8 <= s["cps"] <= 25 for s in st)}

# ---- write ----
cols = ["path", "client_id", "sentence", "text", "duration_ms", "up_votes", "down_votes", "accents", "gender", "age", "file",
        "audio_sha1", "f_digits", "f_bad_chars", "f_unk", "f_mojibake", "f_eval_text_overlap", "f_dev_speaker",
        "f_hi_test_speaker", "f_prev_train_speaker", "decision"]
with open(D / "rows.tsv", "w", encoding="utf-8", newline="") as fo:
    w = csv.DictWriter(fo, cols, delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
(D / "investigation.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(R, indent=1, ensure_ascii=False))
