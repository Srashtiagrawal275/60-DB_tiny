"""English NPTEL, capped at ~3 h per course (owner decision 2026-12-07), from the 6 downloaded files.

Goal: more English lecturers (51 courses instead of 17) without filling the disk. Builds NEW files only:
  data/manifests/en_nptel_more.jsonl          selected clips with decoded-audio measurements
  <data_root>/packed/v1_en_nptel_3h.*          packed 16 kHz int16 PCM + index (same format as v1_train)
  exports/nptel_new_courses/                   20 sample WAVs (one per new course) + manifest.csv for listening
The existing en_nptel manifest, data/splits_v1 and v1_train are only read.

Rules (same as scripts/v1_make_splits.py for NPTEL training clips):
  * metadata pre-filter: alignment_score >= 0.85, 0.5 <= duration <= 20 s, non-empty normalized text,
    0.3 <= words/second <= 6
  * per course: whole videos in seeded random order (seed 1234) while the course total stays <= 3.0 h
    (a video that would push the course over 3 h is skipped; the next smaller one may still fit)
  * after decoding: drop decode errors and near-silent clips (RMS < -55 dBFS); drop clips whose audio hash or
    normalized text (>= 25 chars) appears in the V1 validation/test sets, and internal audio duplicates
Usage: .venv/Scripts/python -I scripts/v1_nptel_more.py
"""
import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from phase2_build_manifest import measure  # noqa: E402
from src.text.normalize import NORMALIZATION_VERSION, dedup_key, normalize_for_asr  # noqa: E402

SR = 16000
CAP_H = 3.0
SEED = 1234
NAME = "v1_en_nptel_3h"
MIN_ALIGN, MIN_DUR, MAX_DUR, WPS_MIN, WPS_MAX, SILENCE_DBFS, LEAK_CHARS = 0.85, 0.5, 20.0, 0.3, 6.0, -55.0, 25


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))
    raw = Path(cfg["data_root"]) / "raw" / "en_nptel"
    packed = Path(cfg["data_root"]) / "packed"
    rec = json.load(open(raw / "_download_record.json", encoding="utf-8"))
    files = [f["file"] for f in rec["splits"]["train"]]
    for p in (packed / f"{NAME}.pcm", ROOT / "data/manifests/en_nptel_more.jsonl", ROOT / "exports/nptel_new_courses"):
        assert not p.exists(), f"{p} exists; refusing to overwrite"

    # courses already in v1_train (for reporting only)
    v1_courses = set()
    for line in open(packed / "v1_train.jsonl", encoding="utf-8"):
        it = json.loads(line)
        if it["source"] == "en_nptel":
            v1_courses.add(it["group"])

    # ---- pass 1: metadata only --------------------------------------------------------------------
    cand = []
    for f in files:
        t = pq.read_table(raw / f, columns=["course_id", "video_id", "duration", "alignment_score", "text"]).to_pydict()
        for i, (c, v, d, a, tx) in enumerate(zip(t["course_id"], t["video_id"], t["duration"],
                                                  t["alignment_score"], t["text"])):
            k = dedup_key(tx or "")
            if (a or 0) < MIN_ALIGN or not (MIN_DUR <= (d or 0) <= MAX_DUR) or not k:
                continue
            if not WPS_MIN <= len(k.split()) / d <= WPS_MAX:
                continue
            cand.append({"file": f, "row": i, "course": str(c), "video": str(v), "meta_dur": d, "align": a,
                         "text": tx})
    videos = defaultdict(lambda: defaultdict(list))
    for e in cand:
        videos[e["course"]][e["video"]].append(e)
    rng = random.Random(SEED)
    chosen = []
    per_course = {}
    for course in sorted(videos):
        names = sorted(videos[course])
        rng.shuffle(names)
        tot = 0.0
        for v in names:
            vd = sum(e["meta_dur"] for e in videos[course][v])
            if tot + vd <= CAP_H * 3600:
                chosen += videos[course][v]
                tot += vd
        per_course[course] = round(tot / 3600, 2)
    want = defaultdict(dict)
    for e in chosen:
        want[e["file"]][e["row"]] = e
    print(f"pass 1: {len(cand)} candidate clips, {len(videos)} courses; selected {len(chosen)} clips, "
          f"{sum(per_course.values()):.1f} h (metadata durations)", flush=True)

    # held-out audio hashes / texts (V1 validation + tests)
    held_sha, held_txt = set(), set()
    for p in sorted((ROOT / "data/splits_v1").glob("*.jsonl")):
        if p.name == "train.jsonl":
            continue
        for line in open(p, encoding="utf-8"):
            e = json.loads(line)
            if e.get("audio_sha1"):
                held_sha.add(e["audio_sha1"])
            if len(e.get("text_key", "")) >= LEAK_CHARS:
                held_txt.add(e["text_key"])

    # ---- pass 2: decode selected rows, measure, pack ------------------------------------------------
    drops, seen = Counter(), set()
    tmp_pcm, tmp_idx = packed / f"{NAME}.pcm.tmp", packed / f"{NAME}.jsonl.tmp"
    man = open(ROOT / "data/manifests/en_nptel_more.jsonl.tmp", "w", encoding="utf-8")
    offset, n_kept, dur_mismatch = 0, 0, 0
    with open(tmp_pcm, "wb") as fp, open(tmp_idx, "w", encoding="utf-8") as fi:
        for f in files:
            rows = want.get(f, {})
            if not rows:
                continue
            pf = pq.ParquetFile(raw / f)
            r = 0
            for batch in pf.iter_batches(batch_size=200, columns=["chunked_audio_filepath"]):
                for a in batch.column(0).to_pylist():
                    e = rows.get(r)
                    r += 1
                    if e is None:
                        continue
                    ab = a["bytes"]
                    ex = {"id": f"en_nptel:{f}:{e['row']}", "source": "en_nptel", "language": "en",
                          "source_split": "train", "parquet": f, "row": e["row"],
                          "group": "nptel-course:" + e["course"], "video_id": e["video"],
                          "alignment_score": e["align"], "text": e["text"], "text_key": dedup_key(e["text"]),
                          "in_v1_train_course": ("nptel-course:" + e["course"]) in v1_courses}
                    try:
                        ex.update(measure(ab))
                        ex["audio_sha1"] = hashlib.sha1(ab).hexdigest()
                    except Exception as err:  # corrupt / undecodable audio
                        drops["decode_error"] += 1
                        ex["decode_error"] = f"{type(err).__name__}: {err}"[:200]
                        man.write(json.dumps(ex, ensure_ascii=False) + "\n")
                        continue
                    reason = None
                    if ex["rms_dbfs"] < SILENCE_DBFS:
                        reason = "near_silent"
                    elif not (MIN_DUR <= ex["duration"] <= MAX_DUR):
                        reason = "decoded_duration_out_of_range"
                    elif ex["audio_sha1"] in held_sha:
                        reason = "audio_in_heldout"
                    elif ex["text_key"] in held_txt:
                        reason = "text_in_heldout"
                    elif ex["audio_sha1"] in seen:
                        reason = "internal_audio_dup"
                    if abs(ex["duration"] - e["meta_dur"]) > 0.1:
                        dur_mismatch += 1
                    ex["dropped"] = reason
                    man.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    if reason:
                        drops[reason] += 1
                        continue
                    seen.add(ex["audio_sha1"])
                    wav, sr = sf.read(io.BytesIO(ab), dtype="float32", always_2d=True)
                    wav = wav.mean(axis=1)
                    if sr != SR:
                        import soxr
                        wav = soxr.resample(wav, sr, SR, quality="HQ").astype(np.float32)
                    pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
                    fp.write(pcm.tobytes())
                    fi.write(json.dumps({"id": ex["id"], "language": "en", "source": "en_nptel",
                                         "group": ex["group"], "raw_text": e["text"],
                                         "text": normalize_for_asr(e["text"]), "offset": offset,
                                         "n": int(len(pcm))}, ensure_ascii=False) + "\n")
                    offset += len(pcm)
                    n_kept += 1
            print(f"pass 2: {f}: {len(rows)} selected rows decoded; kept so far {n_kept}", flush=True)
    man.close()
    tmp_pcm.replace(packed / f"{NAME}.pcm")
    tmp_idx.replace(packed / f"{NAME}.jsonl")
    (ROOT / "data/manifests/en_nptel_more.jsonl.tmp").replace(ROOT / "data/manifests/en_nptel_more.jsonl")
    items = [json.loads(line) for line in open(packed / f"{NAME}.jsonl", encoding="utf-8")]
    course_h = Counter()
    for it in items:
        course_h[it["group"]] += it["n"] / SR / 3600
    meta = {"name": NAME, "clips": n_kept, "hours": round(offset / SR / 3600, 3), "sample_rate": SR,
            "dtype": "int16 little-endian", "text_normalization": NORMALIZATION_VERSION,
            "repo_id": rec["repo_id"], "revision": rec["revision"], "files": files,
            "rule": f"<= {CAP_H} h per course, whole videos, seed {SEED}; V1 NPTEL filters; see script docstring",
            "courses": len(course_h), "courses_new_vs_v1_train": len(set(course_h) - v1_courses),
            "hours_per_course": {k: round(v, 2) for k, v in sorted(course_h.items())},
            "dropped": dict(drops), "decoded_vs_metadata_duration_mismatch_gt_0.1s": dur_mismatch,
            "script": "scripts/v1_nptel_more.py"}
    (packed / f"{NAME}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    # ---- pass 3: 20 sample WAVs, one per NEW course ------------------------------------------------
    ex_dir = ROOT / "exports/nptel_new_courses"
    ex_dir.mkdir(parents=True)
    pcm = np.memmap(packed / f"{NAME}.pcm", dtype="<i2", mode="r")
    by_course = defaultdict(list)
    for it in items:
        if it["group"] not in v1_courses and 3 * SR <= it["n"] <= 10 * SR:
            by_course[it["group"]].append(it)
    rng = random.Random(SEED)
    courses = sorted(by_course)
    rng.shuffle(courses)
    rows = []
    for k, c in enumerate(sorted(courses[:20]), 1):
        it = rng.choice(by_course[c])
        fn = f"{k:02d}_{c.split(':')[1]}.wav"
        sf.write(ex_dir / fn, np.asarray(pcm[it["offset"]: it["offset"] + it["n"]]), SR, subtype="PCM_16")
        rows.append({"file": fn, "course": c, "duration_s": round(it["n"] / SR, 2), "transcript": it["text"],
                     "raw_text": it["raw_text"], "id": it["id"]})
    with open(ex_dir / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: meta[k] for k in ("clips", "hours", "courses", "courses_new_vs_v1_train", "dropped",
                                          "decoded_vs_metadata_duration_mismatch_gt_0.1s")}))


if __name__ == "__main__":
    main()
