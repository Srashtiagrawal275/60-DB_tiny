"""Owner-approved 2026-12-11: extract Common Voice 27.0 Hindi clips for training from the archive ALREADY on D:
(read-only; D: is not written). Output on C: only: C:/STT-60db-data-c/raw/hi_cv27_full/
  clips/<name>.mp3 (selected only, original bytes), rows.tsv (every validated row + decision), stats.json
Filters = approved CV filters: validated.tsv, up_votes >= 2, down_votes == 0, 1 s <= duration <= 15 s.
Speakers of the held-out v1_cv27_hi_test set are excluded. Per-speaker cap is applied later, at packing.
No decoding, no packing, no manifest."""
import csv, io, json, sys, tarfile
from collections import Counter
from pathlib import Path
csv.field_size_limit(1 << 30)
ARC = next(Path("D:/STT-60db-data/raw/hi_cv27_archive").glob("*.tar.gz"))
OUT = Path("C:/STT-60db-data-c/raw/hi_cv27_full")
assert not OUT.exists(), f"{OUT} exists; refusing to overwrite"
(OUT / "clips").mkdir(parents=True)
test_spk = {json.loads(l)["group"].split(":", 1)[1] for l in open("D:/STT-60db-data/packed/v1_cv27_hi_test.jsonl", encoding="utf-8")}
probe_ids = {json.loads(l)["id"].split(":", 1)[1] for l in open("D:/STT-60db-data/packed/v1_cv27_hi_probe.jsonl", encoding="utf-8")}
dur, rows = {}, []
with tarfile.open(ARC, "r:gz") as tf:  # pass 1: metadata
    for m in tf:
        n = m.name.rsplit("/", 1)[-1]
        if n == "clip_durations.tsv":
            for r in csv.DictReader(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
                dur[r["clip"]] = int(float(r["duration[ms]"]))
        elif n == "validated.tsv":
            rows = list(csv.DictReader(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
dec = Counter(); want = set()
for r in rows:
    d = dur.get(r["path"], 0); r["duration_ms"] = d
    if r["client_id"] in test_spk: r["decision"] = "test_speaker"
    elif int(r["down_votes"] or 0) != 0: r["decision"] = "down_votes>0"
    elif int(r["up_votes"] or 0) < 2: r["decision"] = "up_votes<2"
    elif not 1000 <= d <= 15000: r["decision"] = "duration"
    else: r["decision"] = "selected"; want.add(r["path"])
    r["in_d9_probe"] = int(r["path"] in probe_ids); dec[r["decision"]] += 1
got = 0
with tarfile.open(ARC, "r:gz") as tf:  # pass 2: copy selected mp3 bytes
    for m in tf:
        n = m.name.rsplit("/", 1)[-1]
        if n in want:
            (OUT / "clips" / n).write_bytes(tf.extractfile(m).read()); got += 1
cols = list(rows[0].keys())
with open(OUT / "rows.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, cols, delimiter="\t"); w.writeheader(); w.writerows(rows)
sel = [r for r in rows if r["decision"] == "selected"]
st = {"source": str(ARC.name), "validated_rows": len(rows), "decisions": dict(dec), "selected_clips": len(sel),
      "copied_mp3": got, "selected_hours": round(sum(r["duration_ms"] for r in sel) / 3.6e6, 2),
      "selected_speakers": len({r["client_id"] for r in sel}), "test_speakers_excluded": len(test_spk),
      "selected_already_in_d9_probe": sum(r["in_d9_probe"] for r in sel),
      "top10_speaker_share": round(sum(c for _, c in Counter(r["client_id"] for r in sel).most_common(10)) / max(1, len(sel)), 3)}
json.dump(st, open(OUT / "stats.json", "w"), indent=1); print(json.dumps(st, indent=1))
