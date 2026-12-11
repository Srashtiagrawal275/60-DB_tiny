"""Phase 2 (reduced pilot, owner decision 2026-12-02): download a SUBSET of one pinned parquet file.

Held-out sets need only 1-2 h, but each file holds ~7 h. Parquet stores rows in independent
row groups (100 clips each here), so only the needed row groups are downloaded:
  1. read the file footer (row-group byte ranges) with HTTP Range requests;
  2. read only the small duration column of every row group to get exact hours;
  3. pick row groups spread EVENLY across the file (more speakers/recordings than a prefix)
     until the target hours are reached;
  4. download those byte ranges (resumable, retried forever on a flaky network);
  5. write the selected row groups, unchanged, as <data_root>/raw/<source>/<file>
     plus <file>.SUBSET.json recording exactly which row groups / rows were taken.
Every clip is later fully decoded by the manifest builder, so a corrupt range is caught there.

Usage: .venv/Scripts/python scripts/phase2_fetch_subset.py <source_key> <repo file> <hours>
"""
import io
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DURATION_COL = {"hi_shrutilipi": ("duration", 1.0), "en_peoples_speech": ("duration_ms", 1e-3)}


def retry(fn, what):
    for i in range(10_000):
        try:
            return fn()
        except Exception as e:  # flaky network: wait and retry
            wait = min(120, 5 * (i + 1))
            print(f"    {what}: {type(e).__name__}; retry in {wait}s", flush=True)
            time.sleep(wait)


class Resolver:
    """Signed CDN URL for a repo file, refreshed when it expires."""

    def __init__(self, url, auth):
        self.url, self.auth, self.cdn, self.size = url, auth, None, None

    def refresh(self):
        h = requests.head(self.url, headers=self.auth, allow_redirects=True, timeout=60)
        h.raise_for_status()
        self.cdn, self.size = h.url, int(h.headers["Content-Length"])

    def get_range(self, start, end):  # inclusive end
        if self.cdn is None:
            self.refresh()
        r = requests.get(self.cdn, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 90))
        if r.status_code in (401, 403, 410):
            self.cdn = None
            raise IOError("signed URL expired")
        if r.status_code != 206:
            raise IOError(f"HTTP {r.status_code}")
        return r.content


class Sparse(io.RawIOBase):
    """Read-only view of the remote file built from the downloaded byte spans (zeros elsewhere)."""

    def __init__(self, size, spans):
        self.size, self.spans, self.p = size, sorted(spans.items()), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else (self.p + o if w == 1 else self.size + o)
        return self.p

    def readinto(self, b):
        if self.p >= self.size:
            return 0
        n = min(len(b), self.size - self.p)
        out = bytearray(n)
        for start, data in self.spans:
            lo, hi = max(start, self.p), min(start + len(data), self.p + n)
            if lo < hi:
                out[lo - self.p:hi - self.p] = data[lo - start:hi - start]
        b[:n] = out
        self.p += n
        return n


def chunk_span(col):
    start = col.dictionary_page_offset if col.has_dictionary_page and col.dictionary_page_offset else col.data_page_offset
    return start, start + col.total_compressed_size


def fetch_span(res, start, end, part: Path, step=4 << 20):
    """Download bytes [start, end) into part, resuming from part's size."""
    while (have := part.stat().st_size if part.exists() else 0) < end - start:
        a = start + have
        b = min(end, a + step) - 1
        data = retry(lambda: res.get_range(a, b), f"bytes {a}-{b}")
        with open(part, "ab") as f:
            f.write(data)
    return part.read_bytes()


def main():
    key, fname, hours = sys.argv[1], sys.argv[2], float(sys.argv[3])
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    src = cfg["sources"][key]
    raw = Path(cfg["data_root"]) / "raw" / key
    final = raw / fname
    if final.exists():
        print(f"{final} exists, nothing to do")
        return
    work = raw / ".subset_parts" / fname.replace("/", "__")
    work.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{src['repo_id']}/resolve/{src['revision']}/{fname}"
    res = Resolver(url, {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
    retry(res.refresh, "resolve")
    size = res.size

    # 1. footer
    tail = retry(lambda: res.get_range(size - 8, size - 1), "footer length")
    flen = struct.unpack("<i", tail[:4])[0]
    footer = fetch_span(res, size - 8 - flen, size, work / "footer.bin")
    spans = {size - 8 - flen: footer}
    md = pq.ParquetFile(io.BufferedReader(Sparse(size, spans))).metadata
    names = [md.schema.column(i).path for i in range(md.num_columns)]
    dcol, scale = DURATION_COL[key]
    di = names.index(dcol)

    # 2. duration column of every row group (a few KB each) -> exact hours per row group
    rg_hours = []
    for i in range(md.num_row_groups):
        s, e = chunk_span(md.row_group(i).column(di))
        spans[s] = fetch_span(res, s, e, work / f"dur_{i:03d}.bin")
    pf = pq.ParquetFile(io.BufferedReader(Sparse(size, spans)))
    for i in range(md.num_row_groups):
        d = pf.read_row_group(i, columns=[dcol]).column(0).to_pylist()
        rg_hours.append(sum(x or 0 for x in d) * scale / 3600)
    total_h = sum(rg_hours)

    # 3. evenly spread row groups until the target is reached
    n = md.num_row_groups
    for m in range(1, n + 1):
        sel = sorted({min(n - 1, int((k + 0.5) * n / m)) for k in range(m)})
        if sum(rg_hours[i] for i in sel) >= hours:
            break
    sel_h = sum(rg_hours[i] for i in sel)
    print(f"{fname}: {n} row groups, {total_h:.2f} h in file; taking {len(sel)} row groups = {sel_h:.2f} h", flush=True)

    # 4. download the selected row groups (all columns)
    for j, i in enumerate(sel, 1):
        rg = md.row_group(i)
        s = min(chunk_span(rg.column(c))[0] for c in range(rg.num_columns))
        e = max(chunk_span(rg.column(c))[1] for c in range(rg.num_columns))
        spans[s] = fetch_span(res, s, e, work / f"rg_{i:03d}.bin")
        print(f"  row group {i} ({j}/{len(sel)}) {(e - s) / 2**20:.1f} MB done", flush=True)

    # 5. write the subset file (rows unchanged) + provenance
    pf = pq.ParquetFile(io.BufferedReader(Sparse(size, spans)))
    table = pf.read_row_groups(sel)
    tmp = final.with_name(final.name + ".tmp")
    final.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, tmp, row_group_size=100)
    tmp.rename(final)
    starts = [sum(md.row_group(k).num_rows for k in range(i)) for i in sel]
    final.with_name(final.name + ".SUBSET.json").write_text(json.dumps(
        {"source": key, "repo_id": src["repo_id"], "revision": src["revision"], "file": fname,
         "original_bytes": size, "original_rows": md.num_rows, "original_row_groups": n,
         "original_hours": round(total_h, 3), "target_hours": hours, "subset_hours": round(sel_h, 3),
         "row_groups": sel, "original_row_starts": starts, "rows": table.num_rows,
         "note": "reduced pilot (owner decision 2026-12-02): evenly spaced row groups, rows unchanged"},
        indent=1), encoding="utf-8")
    print(f"saved {table.num_rows} rows ({sel_h:.2f} h) -> {final}", flush=True)


if __name__ == "__main__":
    main()
