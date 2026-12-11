"""System-Python half of the CV v21 India packing pipe (2026-12-11). Reads the investigation decisions
(C:/STT-60db-data-c/raw/en_cv21_india_hf/rows.tsv) and the parquet files, applies the final selection, and writes
framed records to stdout for scripts/v2_pack.py --stream (venv; soxr). Writes no files.

Final selection = investigation "keep" (exact India tag, up>=2, down==0, 1-15 s, no CV-dev speaker, clean text, no
sentence shared with any evaluation set) minus rows absent from Mozilla's official CV 27.0 India list (possibly
invalidated later) minus speakers of the CV Hindi test set, then at most CAP_S seconds per speaker (seeded order).
Frame: 4-byte little-endian length + JSON meta, 4-byte length + audio bytes. A summary goes to stderr."""
import csv, json, random, struct, sys
from collections import defaultdict, Counter
from pathlib import Path
import pyarrow.parquet as pq

CAP_S = float(sys.argv[1]) if len(sys.argv) > 1 else 1200.0
D = Path("C:/STT-60db-data-c/raw/en_cv21_india_hf")
csv.field_size_limit(1 << 30)
rows = list(csv.DictReader(open(D / "rows.tsv", encoding="utf-8"), delimiter="\t"))
official = {r["path"] for r in csv.DictReader(open("D:/STT-60db-data/raw/en_cv27_india_v2/india_rows.tsv", encoding="utf-8"), delimiter="\t")}
why = Counter()
cand = []
for r in rows:
    if r["decision"] != "keep": why[r["decision"]] += 1; continue
    if r["path"] not in official: why["not_in_official_cv27"] += 1; continue
    if r["f_hi_test_speaker"] == "True": why["cv_hindi_test_speaker"] += 1; continue
    cand.append(r)
random.Random(0).shuffle(cand)
used, sel = defaultdict(float), {}
for r in cand:
    d = int(r["duration_ms"]) / 1000
    if used[r["client_id"]] + d <= CAP_S:
        used[r["client_id"]] += d; sel[r["path"]] = r
    else:
        why["speaker_cap"] += 1
out = sys.stdout.buffer
n = 0
for f in sorted((D / "parquet").glob("*.parquet")):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        for rec in pf.read_row_group(g, columns=["audio"]).to_pylist():
            a = rec["audio"]; r = sel.get(a["path"])
            if r is None: continue
            meta = {"id": f"en_cv21:{a['path']}", "language": "en", "source": "en_cv21_india", "group": f"cv-speaker:{r['client_id']}",
                    "raw_text": r["sentence"], "text": r["text"], "gender": r["gender"] or None, "age": r["age"] or None,
                    "audio_src": f"hf:Nishanth0408/commonvoice-indian_accent/{f.name}:{a['path']}", "duration_ms": int(r["duration_ms"])}
            mb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
            out.write(struct.pack("<I", len(mb)) + mb + struct.pack("<I", len(a["bytes"])) + a["bytes"]); n += 1
out.flush()
sys.stderr.write(json.dumps({"cap_s": CAP_S, "exported": n, "selected": len(sel), "speakers": len(used),
                             "hours_meta": round(sum(int(r["duration_ms"]) for r in sel.values()) / 3.6e6, 2),
                             "excluded": dict(why)}) + "\n")
