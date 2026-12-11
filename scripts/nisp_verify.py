"""Read-only verification of the NISP 16 kHz download on C: (no writes)."""
import collections, re, sys
from pathlib import Path
import soundfile as sf
B = Path("C:/STT-60db-data-c/raw/nisp")
rows = [l.rstrip("\n").split("\t") for l in open(B / "files.tsv", encoding="utf-8")][1:]
bad = 0; per = collections.defaultdict(lambda: [0, 0.0, set()]); srs = collections.Counter(); ch = collections.Counter()
for g, n, sr, c, d, pk in rows:
    p = B / "wav16k" / g.split("/")[1] / n
    try:
        i = sf.info(p); assert i.samplerate == 16000 and i.channels == 1 and abs(i.frames / 16000 - float(d)) < 0.01
    except Exception: bad += 1; continue
    per[g][0] += 1; per[g][1] += float(d); per[g][2].add(n.split("_")[1]); srs[sr] += 1; ch[c] += 1
on_disk = sum(1 for _ in (B / "wav16k").rglob("*.wav"))
print(f"rows {len(rows)}, wav files on disk {on_disk}, unreadable/mismatch {bad}, input sr {dict(srs)}, input channels {dict(ch)}")
dur = sorted(float(r[4]) for r in rows); print(f"duration s: min {dur[0]:.1f} p50 {dur[len(dur)//2]:.1f} max {dur[-1]:.1f}; >20 s: {sum(x>20 for x in dur)}")
for g, (n, s, spk) in per.items(): print(f"  {g:38s} {n:5d} files {s/3600:6.2f} h {len(spk):3d} speakers")
# English: transcript coverage by item id
meta = B / "meta"; tx = {}
for f in meta.rglob("*_Eng_*.txt"):
    for l in open(f, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*item(\d+)\s+(.*)", l)
        if m: tx[(f.stem, int(m.group(1)))] = m.group(2).strip()
eng = [r for r in rows if "/English_" in r[0]]; hit = empty = 0
for r in eng:
    m = re.match(r"(\w+?_\d+_Eng_[mf])_(\d+)\.wav", r[1]); t = tx.get((m.group(1), int(m.group(2)))) if m else None
    if t: hit += 1
    elif t == "": empty += 1
print(f"English files with a transcript: {hit}/{len(eng)} ({100*hit/len(eng):.1f}%), empty transcript {empty}")
tr = set(open(meta / "train_spkrID").read().split()); te = set(open(meta / "test_spkrID").read().split())
print("speaker split sizes train/test", len(tr), len(te), "example", sorted(te)[:3])
