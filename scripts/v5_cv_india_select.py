"""V5 English variety (owner 2026-12-18: "balanced ... variety of data not only repetition").

1. select: from the CV 27.0 India rows already catalogued (D:/STT-60db-data/raw/en_cv27_india_v2/india_rows.tsv, same
   owner-approved filters: exact "India and South Asia" accent, up_votes >= 2, down_votes == 0, 1-15 s) pick clips NOT
   in training yet, with a cap of 30 min per speaker INCLUDING what the speaker already has in training, so heavy
   contributors do not dominate (seeded). -> experiments/v5/cv_india/wanted.tsv
2. stream: read the official archive once (Mozilla Data Collective, CC0; MDC_API_KEY from .env, never printed or copied)
   and save only the wanted mp3s to D:/STT-60db-data/raw/en_cv27_india_v5/clips (~1 GB). No archive copy on disk.

    python scripts/v5_cv_india_select.py select
    python scripts/v5_cv_india_select.py stream
"""
import csv
import io
import json
import random
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "experiments" / "v5" / "cv_india"
RAW = Path("D:/STT-60db-data/raw/en_cv27_india_v5")
ROWS = Path("D:/STT-60db-data/raw/en_cv27_india_v2/india_rows.tsv")
CAP_S = 30 * 60
csv.field_size_limit(1 << 30)


def select():
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "wanted.tsv"
    assert not dst.exists(), dst
    used = set()
    for l in open("D:/STT-60db-data/packed/v4_full_w4.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["source"] in ("en_cv21_india", "en_cv27_india"):
            used.add(r["id"].split(":", 1)[1])
    rows = list(csv.DictReader(open(ROWS, encoding="utf-8"), delimiter="\t"))
    spk = defaultdict(float)
    for r in rows:
        if r["path"] in used:
            spk[r["client_id"]] += int(r["duration_ms"]) / 1000
    old_spk = set(spk)
    cand = [r for r in rows if r["path"] not in used and int(r["up_votes"]) >= 2 and int(r["down_votes"]) == 0
            and 1000 <= int(r["duration_ms"]) <= 15000]
    random.Random(20261218).shuffle(cand)
    sel = []
    for r in cand:
        d = int(r["duration_ms"]) / 1000
        if spk[r["client_id"]] + d > CAP_S:
            continue
        spk[r["client_id"]] += d
        sel.append(r)
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        for r in sel:
            w.writerow(r)
    s = {"clips": len(sel), "hours": round(sum(int(r["duration_ms"]) for r in sel) / 3.6e6, 2),
         "speakers": len({r["client_id"] for r in sel}),
         "new_speakers": len({r["client_id"] for r in sel} - old_spk),
         "hours_from_new_speakers": round(sum(int(r["duration_ms"]) for r in sel if r["client_id"] not in old_spk) / 3.6e6, 2),
         "cap_minutes_per_speaker_incl_training": CAP_S / 60}
    (OUT / "wanted_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))


def stream():
    import cv_mdc_stream_select as C
    C.CAP_BYTES = 150_000_000_000          # whole archive (~95 GB compressed); no early cut
    wanted = {r["path"] for r in csv.DictReader(open(OUT / "wanted.tsv", encoding="utf-8"), delimiter="\t")}
    (RAW / "clips").mkdir(parents=True, exist_ok=True)
    have = {p.name for p in (RAW / "clips").iterdir()}
    logf = open(OUT / "stream.log", "a", encoding="utf-8")
    t0 = time.time()

    def log(m):
        line = f"[{time.time() - t0:7.0f}s] {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"wanted {len(wanted)}, already saved {len(have & wanted)}")
    s = C.CappedGunzip(log)
    got, seen = len(have & wanted), 0
    with tarfile.open(fileobj=io.BufferedReader(s, 1 << 20), mode="r|") as tf:
        for m in tf:
            if not m.isfile() or "/clips/" not in "/" + m.name:
                continue
            seen += 1
            p = m.name.rsplit("/", 1)[-1]
            if p in wanted and p not in have:
                (RAW / "clips" / p).write_bytes(tf.extractfile(m).read())
                got += 1
                have.add(p)
            if seen % 50000 == 0:
                log(f"mp3 seen {seen}; saved {got}/{len(wanted)}; {s.got / 1e9:.1f} GB read")
            if got >= len(wanted):
                break
    s.resp.close()
    log(f"DONE saved {got}/{len(wanted)}; {s.got / 1e9:.1f} GB read")


if __name__ == "__main__":
    {"select": select, "stream": stream}[sys.argv[1]]()
