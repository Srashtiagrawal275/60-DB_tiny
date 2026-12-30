"""Optional: keep every TinyASR pack, or only the named languages, on disk in TINYASR_HOME for offline use.

    python -m services.tinyasr_api.download [fr ja ...]
"""
import hashlib
import json
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import engine

BASE = engine.BASE
KEEP_FREE = 1024 ** 3


def fetch(home, name, digest):
    part, sha = home / (name + ".part"), hashlib.sha256()
    try:
        with urllib.request.urlopen(BASE + name, timeout=90) as source, part.open("wb") as out:
            while block := source.read(1 << 20):
                sha.update(block)
                out.write(block)
        if sha.hexdigest() != digest:
            raise RuntimeError(f"{name}: checksum does not match")
        part.replace(home / name)
    finally:
        part.unlink(missing_ok=True)
    print("done", name, flush=True)


def main(languages, home=engine.HOME):
    catalog = engine.Catalog(home)
    packs = [p for p, info in catalog.packs.items() if not info["installed"]]
    if languages:
        packs = [p for p in packs if p in {catalog.pack_for(c)[0] for c in languages}]
    files = {i["rfilename"]: i for i in json.loads((home / "meta.json").read_text(encoding="utf-8"))["siblings"]}
    names = [p + ".tzf.gz" for p in packs] + ([] if (home / engine.LID_FILE).exists() else [engine.LID_FILE])
    size = sum(files["models/" + n]["size"] for n in names)
    free = shutil.disk_usage(home).free
    print(f"{len(names)} files, {size / 1e6:.0f} MB, into {home} ({free / 1e6:.0f} MB free)", flush=True)
    if size + KEEP_FREE > free:
        sys.exit("not enough space: this would leave less than 1 GB free on that drive")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: fetch(home, n, files["models/" + n]["lfs"]["sha256"]), names))


if __name__ == "__main__":
    main(sys.argv[1:])
