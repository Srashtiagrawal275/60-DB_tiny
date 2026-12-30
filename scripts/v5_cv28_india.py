"""V5 English variety: new Indian-accent clips from Common Voice Scripted Speech 28.0 - English (Mozilla Data Collective,
dataset cmxnwz1m800fr07o0djeiyo91, CC0-1.0; 27.0 was removed by Mozilla). Owner 2026-12-18: terms accepted, "start the
download ... do not guess anything ... dataset should not be imbalanced".

Selection rules = the owner-approved CV rules used for every CV clip already in training:
  accents == "India and South Asia (India, Pakistan, Sri Lanka)" exactly (no multi-accent values), up_votes >= 2,
  down_votes == 0, 1 s <= duration <= 15 s; plus for V5: not already in training (same file name as the CV 21/27 clips
  in v4_full_w4), at most 30 min per speaker INCLUDING the speaker's clips already in training; clip order inside a
  speaker = sha256(path) (deterministic, no dependence on archive order).

  probe : stream only until validated.tsv is parsed, write the selection (wanted.tsv + summary), stop. Small transfer.
  full  : stream the whole archive once, save only the wanted mp3s to D:/STT-60db-data/raw/en_cv28_india_v5/clips.
          Resumable (already saved files are kept; a restart streams from the start and skips them).
MDC_API_KEY is read from .env and never printed or copied anywhere.

    python scripts/v5_cv28_india.py probe
    python scripts/v5_cv28_india.py full
"""
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cv_mdc_stream_select as C  # noqa: E402  (CappedGunzip, tsv_lines)

DATASET = "cmxnwz1m800fr07o0djeiyo91"
CHECKSUM = "908b059ac64f0b36d1ece5670f86a5761a0d83fde390fd82da897a8f5d3604ac"
INDIA = "India and South Asia (India, Pakistan, Sri Lanka)"
CAP_S = 30 * 60
OUT = ROOT / "experiments" / "v5" / "cv28_india"
RAW = Path("D:/STT-60db-data/raw/en_cv28_india_v5")
OLD_ROWS = Path("D:/STT-60db-data/raw/en_cv27_india_v2/india_rows.tsv")
csv.field_size_limit(1 << 30)


def presigned():
    r = requests.post(f"{C.API}/datasets/{DATASET}/download", headers={"Authorization": f"Bearer {C.key()}"}, timeout=60)
    r.raise_for_status()
    p = r.json()
    assert p["checksum"] == CHECKSUM, "archive changed on the server; stop and re-check"
    return p["downloadUrl"]


C.presigned = presigned
C.CAP_BYTES = 120_000_000_000   # whole archive is 95.2 GB


def used_info():
    used = set()
    for l in open("D:/STT-60db-data/packed/v4_full_w4.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["source"] in ("en_cv21_india", "en_cv27_india"):
            used.add(r["id"].split(":", 1)[1])
    spk_s = defaultdict(float)  # seconds already in training per CV client_id (client ids are stable across releases)
    for r in csv.DictReader(open(OLD_ROWS, encoding="utf-8"), delimiter="\t"):
        if r["path"] in used:
            spk_s[r["client_id"]] += int(r["duration_ms"]) / 1000
    return used, spk_s


def select(rows, durations, used, spk_s):
    reasons = Counter()
    cand = []
    for r in rows:
        d = durations.get(r["path"])
        up, dn = int(r["up_votes"] or 0), int(r["down_votes"] or 0)
        why = ("already_in_training" if r["path"] in used else "down_votes>0" if dn > 0 else "up_votes<2" if up < 2
               else "no_duration" if d is None else "dur<1s" if d < 1000 else "dur>15s" if d > 15000 else "")
        if why:
            reasons[why] += 1
            continue
        cand.append({**r, "duration_ms": d})
    cand.sort(key=lambda r: (r["client_id"], hashlib.sha256(r["path"].encode()).hexdigest()))
    have = defaultdict(float, spk_s)
    sel = []
    for r in cand:
        s = r["duration_ms"] / 1000
        if have[r["client_id"]] + s > CAP_S:
            reasons["speaker_cap_30min"] += 1
            continue
        have[r["client_id"]] += s
        sel.append(r)
    return sel, reasons


def run(full):
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / ("full.log" if full else "probe.log"), "a", encoding="utf-8")
    t0 = time.time()

    def log(m):
        line = f"[{time.time() - t0:7.0f}s] {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    used, spk_s = used_info()
    log(f"CV clips already in training: {len(used)}; their speakers: {len(spk_s)}")
    wanted, sel = None, None
    if full:
        sel = list(csv.DictReader(open(OUT / "wanted.tsv", encoding="utf-8"), delimiter="\t"))
        wanted = {r["path"] for r in sel}
        (RAW / "clips").mkdir(parents=True, exist_ok=True)
        have = {p.name for p in (RAW / "clips").iterdir()} & wanted
        log(f"full: wanted {len(wanted)}, already saved {len(have)}")
    durations, rows, accent_other = {}, [], Counter()
    s = C.CappedGunzip(log)
    seen_mp3, saved = 0, 0
    stop = "archive end"
    with tarfile.open(fileobj=io.BufferedReader(s, 1 << 20), mode="r|") as tf:
        for m in tf:
            name = m.name.rsplit("/", 1)[-1]
            if m.name.endswith("/clip_durations.tsv"):
                f = C.tsv_lines(tf.extractfile(m)); next(f)
                for line in f:
                    if line:
                        c, d = line.split("\t")[:2]; durations[c] = int(float(d))
                log(f"clip_durations.tsv: {len(durations)} rows, {s.got / 1e6:.0f} MB read")
            elif m.name.endswith("/validated.tsv"):
                for r in csv.DictReader(C.tsv_lines(tf.extractfile(m)), delimiter="\t", quoting=csv.QUOTE_NONE):
                    acc = (r.get("accents") or "").strip()
                    if acc == INDIA:
                        rows.append({k: r.get(k, "") for k in ("path", "client_id", "up_votes", "down_votes", "gender",
                                                                "age", "accents", "sentence_domain", "sentence_id",
                                                                "sentence")})
                    elif re.search(r"india|south asia", acc, re.I):
                        accent_other[acc] += 1
                log(f"validated.tsv: exact-India rows {len(rows)}; {s.got / 1e6:.0f} MB read")
                if not full:
                    stop = "probe done"; break
            elif m.isfile() and name.endswith(".mp3"):
                seen_mp3 += 1
                if not full and not rows:
                    stop = "audio comes BEFORE validated.tsv in 28.0 - probe cannot select; stopped"; break
                if full and name in wanted and not (RAW / "clips" / name).exists():
                    (RAW / "clips" / name).write_bytes(tf.extractfile(m).read()); saved += 1
                    if saved + len(have) >= len(wanted):
                        stop = "all wanted clips saved"; break
                if seen_mp3 % 100000 == 0:
                    log(f"mp3 seen {seen_mp3}; saved {saved + (len(have) if full else 0)}/{len(wanted) if full else '-'}; "
                        f"{s.got / 1e9:.1f} GB read")
    s.resp.close()
    log(f"STOP: {stop}; {s.got / 1e9:.2f} GB read")
    if full:
        return
    if not rows:
        return
    sel, reasons = select(rows, durations, used, spk_s)
    with open(OUT / "wanted.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(sel)
    spk = Counter(r["client_id"] for r in sel)
    hours = sum(r["duration_ms"] for r in sel) / 3.6e6
    S = {"dataset": f"MDC {DATASET} (CV 28.0 English, CC0)", "exact_india_rows": len(rows),
         "selected_clips": len(sel), "selected_hours": round(hours, 2), "selected_speakers": len(spk),
         "new_speakers_not_in_training": len(set(spk) - set(spk_s)),
         "hours_from_new_speakers": round(sum(r["duration_ms"] for r in sel if r["client_id"] not in spk_s) / 3.6e6, 2),
         "max_minutes_per_speaker_selected": round(max(sum(r["duration_ms"] for r in sel if r["client_id"] == c)
                                                   for c in spk) / 6e4, 1),
         "gender_hours": {g or "unknown": round(sum(r["duration_ms"] for r in sel if r["gender"] == g) / 3.6e6, 2)
                          for g in sorted({r["gender"] for r in sel})},
         "rejections": dict(reasons.most_common()), "other_india_accent_labels_not_used": dict(accent_other.most_common(8)),
         "mb_read_for_probe": round(s.got / 1e6)}
    (OUT / "wanted_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    run(sys.argv[1] == "full")
