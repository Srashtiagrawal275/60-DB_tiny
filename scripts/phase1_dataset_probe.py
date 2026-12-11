"""Phase 1 read-only probe of candidate public Hugging Face datasets.

Uses only the Hugging Face Hub API and the dataset-viewer API
(datasets-server.huggingface.co). No audio files are downloaded: the script
collects sizes, splits, column statistics and small text samples.
Output: experiments/phase1_dataset_audit/<dataset>.json

Usage:  python -I scripts/phase1_dataset_probe.py <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import requests

DATASETS = {
    # role: (dataset id, configs to sample, text column)
    "en_primary": ("MLCommons/peoples_speech", ["clean"], "text"),
    "en_alt": ("ylacombe/english_dialects", ["southern_male"], "text"),
    "hi_primary": ("Paytmlabs/S2R_Shrutilipi_hindi", ["hindi"], "text"),
    "hi_alt": ("ketav/parakeet-hindi-asr", [], None),
    "hien_primary": ("dianavdavidson/MUCS-Hinglish", ["default"], "transcript"),
    "hien_alt": ("agarwalayushi/hinglish", ["default"], "text"),
}
VIEWER = "https://datasets-server.huggingface.co"
HUB = "https://huggingface.co/api/datasets"
S = requests.Session()
S.headers["User-Agent"] = "dataset-audit-script"


def get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503):
                time.sleep(3 * (i + 1))
                continue
            return {"_error": r.status_code, "_body": r.text[:300]}
        except requests.RequestException as e:  # network hiccup
            err = str(e)
            time.sleep(3)
    return {"_error": "request_failed", "_body": err[:300]}


def strip_audio(row):
    out = {}
    for k, v in row.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "src" in v[0]:
            out[k] = "<audio omitted>"
        elif isinstance(v, dict) and "src" in v:
            out[k] = "<audio omitted>"
        else:
            out[k] = v
    return out


def probe(role, ds, configs, text_col):
    rep = {"role": role, "dataset": ds}
    rep["hub_tree_top"] = get(f"{HUB}/{ds}/tree/main")
    # total repo file sizes (recursive listing)
    tree = get(f"{HUB}/{ds}/tree/main", params={"recursive": "true"})
    if isinstance(tree, list):
        tot = sum(f.get("size", 0) or 0 for f in tree if f.get("type") == "file")
        by_dir = {}
        for f in tree:
            if f.get("type") == "file":
                top = f["path"].split("/")[0] if "/" in f["path"] else "."
                by_dir[top] = by_dir.get(top, 0) + (f.get("size", 0) or 0)
        rep["repo_bytes_total"] = tot
        rep["repo_bytes_by_top_dir"] = by_dir
        rep["repo_file_count"] = sum(1 for f in tree if f.get("type") == "file")
    else:
        rep["repo_tree_error"] = tree
    rep["viewer_is_valid"] = get(f"{VIEWER}/is-valid", {"dataset": ds})
    rep["viewer_splits"] = get(f"{VIEWER}/splits", {"dataset": ds})
    rep["viewer_size"] = get(f"{VIEWER}/size", {"dataset": ds})
    rep["samples"] = {}
    for cfg in configs:
        splits = [s["split"] for s in rep["viewer_splits"].get("splits", []) if s["config"] == cfg]
        for sp in splits:
            key = f"{cfg}/{sp}"
            stats = get(f"{VIEWER}/statistics", {"dataset": ds, "config": cfg, "split": sp})
            rows = get(f"{VIEWER}/rows", {"dataset": ds, "config": cfg, "split": sp, "offset": 0, "length": 100})
            feats = rows.get("features") if isinstance(rows, dict) else None
            rws = [strip_audio(r["row"]) for r in rows.get("rows", [])] if isinstance(rows, dict) else []
            rep["samples"][key] = {
                "statistics": stats,
                "features": feats,
                "num_rows_total": rows.get("num_rows_total") if isinstance(rows, dict) else None,
                "rows_first100": rws,
            }
    return rep


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for role, (ds, cfgs, col) in DATASETS.items():
        print("probing", ds, flush=True)
        rep = probe(role, ds, cfgs, col)
        (out / (ds.replace("/", "__") + ".json")).write_text(
            json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
