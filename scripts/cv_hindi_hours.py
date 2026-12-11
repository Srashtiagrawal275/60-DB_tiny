"""Read-only: hours of the full Common Voice 27.0 Hindi archive already on D: (reads TSVs inside the tar.gz in memory)."""
import tarfile, csv, io, collections, sys
csv.field_size_limit(1 << 30)
A = "D:/STT-60db-data/raw/hi_cv27_archive/common-voice-scripted-speech-27-0-hindi-25c8439c.tar.gz"
want = ("validated.tsv", "clip_durations.tsv", "train.tsv", "dev.tsv", "test.tsv", "other.tsv", "invalidated.tsv")
tabs = {}
with tarfile.open(A, "r:gz") as tf:
    for m in tf:
        b = m.name.rsplit("/", 1)[-1]
        if b in want: tabs[b] = list(csv.DictReader(io.TextIOWrapper(tf.extractfile(m), encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
dur = {r["clip"]: int(r["duration[ms]"]) for r in tabs.get("clip_durations.tsv", [])}
for n in ("validated.tsv", "other.tsv", "invalidated.tsv", "train.tsv", "dev.tsv", "test.tsv"):
    rs = tabs.get(n, [])
    h = sum(dur.get(r["path"], 0) for r in rs) / 3.6e6
    print(f"{n:16s} {len(rs):6d} clips {h:6.1f} h {len({r['client_id'] for r in rs}):5d} speakers")
v = [r for r in tabs.get("validated.tsv", []) if int(r.get("down_votes") or 0) == 0 and int(r.get("up_votes") or 0) >= 2]
print(f"validated, up>=2 & down==0: {len(v)} clips {sum(dur.get(r['path'],0) for r in v)/3.6e6:.1f} h")
