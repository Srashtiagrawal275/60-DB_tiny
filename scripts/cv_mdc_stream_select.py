"""Stream the official Common Voice 27.0 English archive (Mozilla Data Collective) and keep
only Indian-accent clips that pass the owner-approved filters. Owner approval 2026-12-09.

Hard rules (owner):
  * transfer cap 4 GB (4,000,000,000 compressed bytes), enforced server-side with an HTTP
    Range end AND client-side; never exceeded
  * nothing but selected clips + metadata is written; no archive / temp archive on disk
  * filters, not relaxed: accents == India and South Asia (only that tag), up_votes >= 2,
    down_votes == 0, 1 s <= duration <= 15 s, per-speaker cap
  * People's Speech and Svarah are not touched
  * stop at TARGET_HOURS of selected audio, or at the cap (then report)

Output: D:/STT-60db-data/raw/en_cv27_india/
  clips/<name>.mp3, india_rows.tsv (every exact-India validated row + decision),
  selected.tsv, stats.json, progress.log
"""
import argparse, csv, io, json, re, sys, tarfile, time, zlib
from collections import Counter, defaultdict
from pathlib import Path
import requests

DATASET = "cmu5jplf300nwmh07iqvk9leo"
API = "https://mozilladatacollective.com/api"
CAP_BYTES = 4_000_000_000 - 262_144  # 4 GB total incl. the 0.26 MB of the failed first attempt
CHUNK = 1 << 16
ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(1 << 30)


def key():
    for l in ROOT.joinpath(".env").read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"\s*MDC_API_KEY\s*=\s*(.*)", l)
        if m:
            return m.group(1).strip().strip('"').strip("'")
    sys.exit("MDC_API_KEY not in .env")


def presigned():
    r = requests.post(f"{API}/datasets/{DATASET}/download",
                      headers={"Authorization": f"Bearer {key()}"}, timeout=60)
    r.raise_for_status()
    p = r.json()
    assert p["checksum"] == "2fbc16e9811e0a727c7fde5c71158a9295a2aa5e26f9ec21b305f0a8368a10c7"
    return p["downloadUrl"]


class CappedGunzip(io.RawIOBase):
    """HTTP Range stream -> gunzip, never fetching beyond CAP_BYTES; reconnects on drop."""
    def __init__(self, log):
        self.url = presigned(); self.log = log
        self.d = zlib.decompressobj(31); self.buf = bytearray(); self.got = 0
        self.capped = False; self._open()

    def _open(self):
        for attempt in range(8):
            try:
                if attempt:
                    self.url = presigned()
                self.resp = requests.get(self.url, stream=True, timeout=120,
                                         headers={"Range": f"bytes={self.got}-{CAP_BYTES - 1}"})
                if self.resp.status_code not in (200, 206):
                    raise IOError(f"HTTP {self.resp.status_code}")
                if self.got and self.resp.status_code != 206:
                    raise IOError("server ignored Range on resume")
                self.it = self.resp.iter_content(CHUNK); return
            except Exception as e:
                self.log(f"open failed ({e}); retry {attempt + 1}"); time.sleep(10 * (attempt + 1))
        raise IOError("could not (re)open stream")

    def readable(self): return True

    def readinto(self, b):
        while len(self.buf) < len(b):
            if self.got >= CAP_BYTES:
                self.capped = True; break
            try:
                c = next(self.it)
            except StopIteration:
                if self.got >= CAP_BYTES: self.capped = True
                break
            except Exception as e:
                self.log(f"stream error at {self.got} B ({type(e).__name__}); reconnecting")
                self._open(); continue
            c = c[: CAP_BYTES - self.got]
            self.got += len(c); self.buf += self.d.decompress(c)
        n = min(len(b), len(self.buf)); b[:n] = self.buf[:n]; del self.buf[:n]
        return n


def tsv_lines(fobj):
    """Yield decoded lines from a streamed tar member (TextIOWrapper needs seekable)."""
    rest = b""
    while True:
        c = fobj.read(1 << 20)
        if not c:
            break
        rest += c
        *lines, rest = rest.split(b"\n")
        for l in lines:
            yield l.decode("utf-8").rstrip("\r")
    if rest:
        yield rest.decode("utf-8").rstrip("\r")


def main():
    global CAP_BYTES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/STT-60db-data/raw/en_cv27_india")
    ap.add_argument("--target_hours", type=float, default=2.3)
    ap.add_argument("--speaker_cap_s", type=float, default=120.0)
    ap.add_argument("--cap_bytes", type=int, default=4_000_000_000)
    a = ap.parse_args()
    CAP_BYTES = a.cap_bytes
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty; refusing to overwrite")
    (out / "clips").mkdir(parents=True, exist_ok=True)
    logf = open(out / "progress.log", "a", encoding="utf-8")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:7.0f}s] {msg}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    durations = {}            # clip -> ms (all clips; needed before validated.tsv is seen)
    accent_values = Counter() # accents values mentioning India/South Asia (audit of "exact")
    reasons = Counter()
    rows = {}                 # path -> row dict for exact-India validated rows
    wanted = set()            # passed metadata filters, awaiting audio
    spk_s = defaultdict(float)
    sel, sel_s, seen_mp3 = [], 0.0, 0
    target_s = a.target_hours * 3600
    INDIA = None
    s = CappedGunzip(log)
    stop = "archive end"
    try:
        with tarfile.open(fileobj=io.BufferedReader(s, 1 << 20), mode="r|") as tf:
            for m in tf:
                name = m.name.split("/", 2)[-1] if m.name.count("/") >= 2 else m.name
                if name == "clip_durations.tsv":
                    f = tsv_lines(tf.extractfile(m))
                    next(f)
                    for line in f:
                        if line:
                            c, d = line.split("\t")[:2]; durations[c] = int(float(d))
                    log(f"clip_durations: {len(durations)} rows; {s.got/1e6:.0f} MB read")
                elif name == "validated.tsv":
                    rd = csv.DictReader(tsv_lines(tf.extractfile(m)),
                                        delimiter="\t", quoting=csv.QUOTE_NONE)
                    n = 0
                    for r in rd:
                        n += 1
                        acc = (r.get("accents") or "").strip()
                        if re.search(r"india|south asia", acc, re.I):
                            accent_values[acc] += 1
                        if not acc.startswith("India and South Asia") or "|" in acc:
                            continue
                        INDIA = INDIA or acc
                        if acc != INDIA:
                            reasons["india_label_variant"] += 1; continue
                        up, dn = int(r["up_votes"] or 0), int(r["down_votes"] or 0)
                        dur = durations.get(r["path"])
                        why = ("down_votes>0" if dn > 0 else "up_votes<2" if up < 2 else
                               "no_duration" if dur is None else
                               "dur<1s" if dur < 1000 else "dur>15s" if dur > 15000 else "")
                        r = {k: r.get(k, "") for k in ("client_id", "path", "sentence_id", "sentence",
                             "up_votes", "down_votes", "age", "gender", "accents", "sentence_domain")}
                        r["duration_ms"] = dur; r["decision"] = why or "pending_audio"
                        rows[r["path"]] = r
                        if why: reasons[why] += 1
                        else: wanted.add(r["path"])
                    log(f"validated.tsv: {n} rows; exact-India {len(rows)}; pass metadata {len(wanted)}; "
                        f"{sum(r['duration_ms'] or 0 for p, r in rows.items() if p in wanted)/3.6e6:.1f} h; "
                        f"{s.got/1e6:.0f} MB read")
                    del durations; durations = {}
                elif name.startswith("clips/") and m.isfile():
                    seen_mp3 += 1
                    if not rows and INDIA is None:
                        stop = "audio before validated.tsv (cannot select) - stopped"; break
                    p = name[len("clips/"):]
                    if p in wanted:
                        r = rows[p]; d = r["duration_ms"] / 1000
                        if spk_s[r["client_id"]] + d > a.speaker_cap_s:
                            r["decision"] = "speaker_cap"; reasons["speaker_cap"] += 1
                        else:
                            (out / "clips" / p).write_bytes(tf.extractfile(m).read())
                            spk_s[r["client_id"]] += d; sel_s += d; r["decision"] = "selected"; sel.append(p)
                        wanted.discard(p)
                        if sel_s >= target_s:
                            stop = "target reached"; break
                    if seen_mp3 % 20000 == 0:
                        log(f"mp3 seen {seen_mp3}; selected {len(sel)} clips / {sel_s/3600:.2f} h / "
                            f"{len(spk_s)} spk; {s.got/1e9:.2f} GB read")
    except Exception as e:
        stop = f"stream/tar stopped: {type(e).__name__}: {e}"
    if s.capped:
        stop = "4 GB transfer cap reached"
    s.resp.close()
    for p in wanted:
        rows[p]["decision"] = "not_reached"; reasons["not_reached_before_stop"] += 1
    cols = ["path", "client_id", "duration_ms", "up_votes", "down_votes", "gender", "age",
            "accents", "sentence_domain", "sentence_id", "sentence", "decision"]
    for fn, keep in (("india_rows.tsv", lambda r: True), ("selected.tsv", lambda r: r["decision"] == "selected")):
        with open(out / fn, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore", quoting=csv.QUOTE_NONE,
                               escapechar="\\")
            w.writeheader(); [w.writerow(r) for r in rows.values() if keep(r)]
    stats = {
        "source": "Mozilla Data Collective, Common Voice Scripted Speech 27.0 - English "
                  "(cv-corpus-27.0-2026-09-11), CC0-1.0, dataset " + DATASET,
        "stop_reason": stop, "compressed_bytes_transferred": s.got, "cap_bytes": CAP_BYTES,
        "mp3_members_seen": seen_mp3, "india_label_used": INDIA,
        "india_accent_values_seen": accent_values.most_common(15),
        "exact_india_validated_rows": len(rows),
        "selected_clips": len(sel), "selected_hours": round(sel_s / 3600, 4),
        "selected_speakers": len(spk_s), "max_speaker_s": round(max(spk_s.values(), default=0), 1),
        "filters": {"accent": "exact single tag", "up_votes": ">=2", "down_votes": "==0",
                    "duration_s": [1, 15], "speaker_cap_s": a.speaker_cap_s, "target_hours": a.target_hours},
        "rejection_reasons": dict(reasons),
        "stored_bytes": sum(f.stat().st_size for f in (out / "clips").iterdir()),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log("DONE " + json.dumps({k: stats[k] for k in ("stop_reason", "compressed_bytes_transferred",
        "selected_clips", "selected_hours", "selected_speakers")}))


if __name__ == "__main__":
    main()
