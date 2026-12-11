"""Owner-approved 2026-12-11: stream NISP (github iiscleap/NISP-Dataset, CC BY 4.0) to C: only.

Groups: Hindi_master/English_Hindi, Hindi_master/Hindi, and the English recordings of the Kannada, Malayalam,
Tamil and Telugu speakers (~11.7 GB transfer). No archive is written to disk: the split parts are streamed back to
back (HTTP Range resume on network errors), the outer gzip layer and the inner tar.gz are decoded in memory, and
each 48 kHz WAV is converted to 16 kHz mono int16 (soxr HQ, same as earlier CV packing) and saved as a WAV.

Output: C:/STT-60db-data-c/raw/nisp/wav16k/<group>/<name>.wav, files.tsv (one row per file), progress.log,
<group>.done markers. Re-running skips finished groups and existing files. No packing, no manifests.
"""
import io, sys, tarfile, time, zlib, json, shutil
from pathlib import Path
import numpy as np, requests, soundfile as sf, soxr

R = "https://raw.githubusercontent.com/iiscleap/NISP-Dataset/master/"
OUT = Path("C:/STT-60db-data-c/raw/nisp")
TREE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / "meta/tree.json"
GROUPS = ["Hindi_master/English_Hindi", "Hindi_master/Hindi", "Kannada_master/English_Kannada",
          "Malayalam_master/English_Malayalam", "Tamil_master/English_Tamil", "Telugu_master/English_Telugu"]
MIN_FREE_GB = 10.0
log_f = open(OUT / "progress.log", "a", encoding="utf-8")
T0 = time.time()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time()-T0)/60:6.1f} min] {msg}"
    print(line, flush=True); log_f.write(line + "\n"); log_f.flush()


class Parts(io.RawIOBase):
    """Concatenation of HTTP parts with Range-resume, passed through the outer gzip layer."""
    def __init__(self, urls):
        self.urls, self.i, self.pos, self.r, self.it = list(urls), 0, 0, None, None
        self.d = zlib.decompressobj(31); self.buf = b""; self.net = 0

    def readable(self): return True

    def _chunk(self):
        for attempt in range(30):
            try:
                if self.it is None:
                    if self.i >= len(self.urls): return None
                    h = {"Range": f"bytes={self.pos}-"} if self.pos else {}
                    self.r = requests.get(self.urls[self.i], headers=h, stream=True, timeout=60)
                    if self.pos and self.r.status_code != 206: raise IOError(f"no range support {self.r.status_code}")
                    self.r.raise_for_status(); self.it = self.r.iter_content(1 << 16)
                c = next(self.it, None)
                if c is None:
                    self.r.close(); self.it = None; self.i += 1; self.pos = 0; continue
                self.pos += len(c); self.net += len(c); return c
            except Exception as e:
                log(f"  network error part {self.i} at {self.pos}: {type(e).__name__}; retry {attempt+1}")
                try: self.r.close()
                except Exception: pass
                self.it = None; time.sleep(min(60, 5 * (attempt + 1)))
        raise SystemExit("too many network errors")

    def readinto(self, b):
        while len(self.buf) < len(b):
            c = self._chunk()
            if c is None:
                self.buf += self.d.flush(); break
            self.buf += self.d.decompress(c)
            if self.d.eof and self.d.unused_data:  # concatenated gzip members in the outer layer
                rest = self.d.unused_data; self.d = zlib.decompressobj(31); self.buf += self.d.decompress(rest)
        k = min(len(b), len(self.buf)); b[:k] = self.buf[:k]; self.buf = self.buf[k:]; return k


def main():
    tree = json.load(open(TREE, encoding="utf-8"))["tree"]
    files_tsv = OUT / "files.tsv"
    new_tsv = not files_tsv.exists()
    tsv = open(files_tsv, "a", encoding="utf-8")
    if new_tsv: tsv.write("group\tname\tsr_in\tchannels\tdur_s\tpeak\n")
    total_net = 0
    for g in GROUPS:
        done = OUT / (g.replace("/", "__") + ".done")
        if done.exists(): log(f"skip {g} (done)"); continue
        parts = sorted(x["path"] for x in tree if x["type"] == "blob" and x["path"].startswith(g + "/RECS.tar.gz."))
        gdir = OUT / "wav16k" / g.split("/")[1]; gdir.mkdir(parents=True, exist_ok=True)
        log(f"start {g}: {len(parts)} parts")
        src = Parts(R + p for p in parts)
        n = sec = skipped = 0
        with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|gz") as tf:
            for m in tf:
                if not (m.isfile() and m.name.lower().endswith(".wav")): continue
                name = m.name.rsplit("/", 1)[-1]; dst = gdir / name
                data = tf.extractfile(m).read()
                if dst.exists(): skipped += 1; continue
                x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
                ch = x.shape[1]; x = x.mean(1)
                y = soxr.resample(x, sr, 16000, quality="HQ") if sr != 16000 else x
                y = np.clip(np.round(y * 32767), -32768, 32767).astype("<i2")
                tmp = dst.with_suffix(".part"); sf.write(tmp, y, 16000, subtype="PCM_16", format="WAV"); tmp.replace(dst)
                d = len(y) / 16000; n += 1; sec += d
                tsv.write(f"{g}\t{name}\t{sr}\t{ch}\t{d:.3f}\t{float(np.abs(x).max()):.4f}\n")
                if n % 500 == 0:
                    tsv.flush()
                    free = shutil.disk_usage("C:/").free / 1e9
                    log(f"  {g}: {n} files, {sec/3600:.2f} h, net {src.net/1e9:.2f} GB, C: free {free:.1f} GB")
                    if free < MIN_FREE_GB: raise SystemExit(f"C: free below {MIN_FREE_GB} GB; stopping safely")
        tsv.flush(); total_net += src.net
        done.write_text(json.dumps({"files": n, "skipped_existing": skipped, "hours": round(sec / 3600, 3),
                                    "net_bytes": src.net, "parts": len(parts)}))
        log(f"done {g}: {n} files ({skipped} already present), {sec/3600:.2f} h, net {src.net/1e9:.2f} GB")
    log(f"ALL DONE. network this run {total_net/1e9:.2f} GB")


if __name__ == "__main__":
    main()
