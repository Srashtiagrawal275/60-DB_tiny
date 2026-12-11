"""Read-only: real hours of Common Voice 27.0 English 'India and South Asia' (exact tag) validated clips,
from india_rows.tsv written by the 2026-12-09 stream (every exact-India validated row). No network."""
import csv, sys, collections
csv.field_size_limit(1 << 30)
rows = list(csv.DictReader(open("D:/STT-60db-data/raw/en_cv27_india_v2/india_rows.tsv", encoding="utf-8"), delimiter="\t"))
used = {r["path"] for r in csv.DictReader(open("D:/STT-60db-data/raw/en_cv27_india_v2/selected.tsv", encoding="utf-8"), delimiter="\t")}
def summ(name, rs):
    h = sum(int(r["duration_ms"]) for r in rs) / 3.6e6
    spk = collections.Counter(r["client_id"] for r in rs)
    top = sum(sorted((v for v in spk.values()), reverse=True)[:10]) / max(1, len(rs))
    print(f"{name:52s} {len(rs):7d} clips {h:7.1f} h {len(spk):5d} spk  top-10 speakers {100*top:4.1f}% of clips")
    return rs
summ("all exact-India validated", rows)
f1 = summ("down_votes==0", [r for r in rows if int(r["down_votes"] or 0) == 0])
f2 = summ("+ up_votes>=2", [r for r in f1 if int(r["up_votes"] or 0) >= 2])
f3 = summ("+ 1-15 s (approved D6 filter)", [r for r in f2 if 1000 <= int(r["duration_ms"]) <= 15000])
sent = collections.Counter(r["sentence"] for r in f3)
print(f"   distinct sentences {len(sent)}; already downloaded (selected) {len(used)}")
for cap in (120, 300, 600, 1800):
    per = collections.Counter(); keep = []
    for r in f3:
        d = int(r["duration_ms"]) / 1000
        if per[r["client_id"]] + d <= cap: per[r["client_id"]] += d; keep.append(r)
    summ(f"+ per-speaker cap {cap//60} min", keep)
