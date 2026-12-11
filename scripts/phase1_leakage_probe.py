"""Phase 1 read-only leakage checks via the HF dataset-viewer API (text only).

1. MUCS-Hinglish: do any test speakers also appear in train?
2. MUCS test transcripts vs Shekharmeena/hinglish-test-tts (a source inside
   agarwalayushi/hinglish): exact-text overlap.
3. MUCS test transcripts appearing inside agarwalayushi/hinglish (viewer search).

Usage: python -I scripts/phase1_leakage_probe.py <out_json>
"""
import json
import sys
import time
import unicodedata

import requests

V = "https://datasets-server.huggingface.co"
S = requests.Session()
S.headers["User-Agent"] = "dataset-audit-script"


def get(path, **params):
    for i in range(4):
        r = S.get(V + path, params=params, timeout=90)
        if r.status_code == 200:
            return r.json()
        time.sleep(3 * (i + 1))
    return {"_error": r.status_code, "_body": r.text[:200]}


def all_rows(ds, cfg, split, cols):
    out, off = [], 0
    while True:
        j = get("/rows", dataset=ds, config=cfg, split=split, offset=off, length=100)
        rows = j.get("rows", [])
        if not rows:
            break
        out += [{c: r["row"].get(c) for c in cols} for r in rows]
        off += len(rows)
        if off >= j.get("num_rows_total", 0):
            break
    return out


def norm(t):
    t = unicodedata.normalize("NFC", t or "").lower()
    t = t.replace("<hi-en>", "")
    return " ".join(t.split())


def main():
    rep = {}
    test = all_rows("dianavdavidson/MUCS-Hinglish", "default", "test", ["speaker_id", "transcript", "segment_id"])
    rep["mucs_test_rows_fetched"] = len(test)
    spk = sorted({r["speaker_id"] for r in test})
    rep["mucs_test_speakers"] = len(spk)
    overlap = {}
    for s in spk:
        j = get("/filter", dataset="dianavdavidson/MUCS-Hinglish", config="default", split="train",
                where=f"\"speaker_id\"='{s}'", length=1)
        overlap[s] = j.get("num_rows_total", j)
    rep["mucs_test_speaker_rows_in_train"] = overlap
    rep["mucs_test_speakers_also_in_train"] = [s for s, n in overlap.items() if isinstance(n, int) and n > 0]

    # Video/lecture-level overlap: segment_id = <speaker>_<lectureid>_<part>
    test_lect = sorted({r["segment_id"].rsplit("_", 1)[0] for r in test})
    rep["mucs_test_lectures"] = len(test_lect)

    sh = all_rows("Shekharmeena/hinglish-test-tts", "default", "train", ["text", "transcript", "sentence"])
    rep["shekharmeena_rows_fetched"] = len(sh)
    sh_txt = {norm(r.get("text") or r.get("transcript") or r.get("sentence")) for r in sh}
    te_txt = {norm(r["transcript"]) for r in test}
    inter = sh_txt & te_txt
    rep["shekharmeena_vs_mucs_test_exact_overlap"] = len(inter)
    rep["mucs_test_unique_texts"] = len(te_txt)
    rep["shekharmeena_unique_texts"] = len(sh_txt)
    rep["overlap_examples"] = sorted(inter)[:5]

    # Search a sample of long MUCS test transcripts inside agarwalayushi/hinglish
    probes = sorted({r["transcript"] for r in test if len(r["transcript"]) > 60})[:15]
    hits = []
    for t in probes:
        j = get("/search", dataset="agarwalayushi/hinglish", config="default", split="train",
                query=t, offset=0, length=3)
        found = [norm(r["row"].get("text")) for r in j.get("rows", [])]
        hits.append({"query": t, "num_rows_total": j.get("num_rows_total"),
                     "partial": j.get("partial"),
                     "exact_substring_hit": any(norm(t) in f for f in found)})
    rep["agarwalayushi_search_for_mucs_test"] = hits
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
