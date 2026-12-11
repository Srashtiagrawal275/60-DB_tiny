"""Read-only probe of the official Common Voice 27.0 English archive on Mozilla Data Collective.

Downloads NO audio to disk. It:
  1. asks whether a sample archive exists (no download of it),
  2. opens a download session (presigned URL; never printed),
  3. streams only the first --mb megabytes of the .tar.gz through gzip+tar in memory and
     lists the member order, to learn where the TSV metadata sits.
The API key is read from .env (MDC_API_KEY) and is never printed.
"""
import argparse, io, json, re, sys, tarfile, zlib
from pathlib import Path
import requests

DATASET = "cmu5jplf300nwmh07iqvk9leo"  # Common Voice Scripted Speech 27.0 - English
API = "https://mozilladatacollective.com/api"


def key():
    for l in Path(__file__).resolve().parents[1].joinpath(".env").read_text(encoding="utf-8-sig").splitlines():
        m = re.match(r"\s*MDC_API_KEY\s*=\s*(.*)", l)
        if m:
            return m.group(1).strip().strip('"').strip("'")
    sys.exit("MDC_API_KEY not in .env")


class Stream(io.RawIOBase):
    """gzip-decompressing reader over an HTTP stream, stopping after `limit` compressed bytes."""
    def __init__(self, resp, limit):
        self.it = resp.iter_content(1 << 16); self.d = zlib.decompressobj(31)
        self.buf = b""; self.read_c = 0; self.limit = limit
    def readable(self): return True
    def readinto(self, b):
        while len(self.buf) < len(b) and self.read_c < self.limit:
            try: c = next(self.it)
            except StopIteration: break
            self.read_c += len(c); self.buf += self.d.decompress(c)
        n = min(len(b), len(self.buf)); b[:n] = self.buf[:n]; self.buf = self.buf[n:]
        return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mb", type=int, default=50); a = ap.parse_args()
    h = {"Authorization": f"Bearer {key()}"}
    out = {}
    r = requests.post(f"{API}/datasets/{DATASET}/sample-download", headers=h, timeout=60)
    out["sample_status"] = r.status_code
    if r.ok:
        p = r.json(); out["sample"] = {k: p.get(k) for k in ("filename", "sizeBytes")}
    r = requests.post(f"{API}/datasets/{DATASET}/download", headers=h, timeout=60)
    out["download_session_status"] = r.status_code
    if not r.ok:
        out["error"] = r.text[:300]; print(json.dumps(out, indent=1)); return
    p = r.json(); url = p["downloadUrl"]
    out["archive"] = {k: p.get(k) for k in ("filename", "sizeBytes", "checksum", "expiresAt")}
    resp = requests.get(url, stream=True, timeout=120)
    out["range_supported"] = resp.headers.get("Accept-Ranges")
    s = Stream(resp, a.mb << 20)
    members, kinds = [], {}
    try:
        with tarfile.open(fileobj=io.BufferedReader(s, 1 << 20), mode="r|") as tf:
            for m in tf:
                ext = m.name.rsplit(".", 1)[-1] if "." in m.name else "dir"
                kinds[ext] = kinds.get(ext, 0) + 1
                if ext != "mp3" or kinds[ext] <= 3:
                    members.append((m.name, m.size))
    except Exception as e:
        out["stopped"] = f"{type(e).__name__} after {s.read_c/2**20:.1f} MB compressed"
    resp.close()
    out["compressed_mb_read"] = round(s.read_c / 2**20, 1)
    out["member_counts"] = kinds
    out["members_in_order(non-mp3 + first 3 mp3)"] = members[:80]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
