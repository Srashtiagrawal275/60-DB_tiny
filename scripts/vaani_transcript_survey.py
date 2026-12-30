"""Vaani transcript survey (2026-12-14) - READ-ONLY, text columns only (no audio is downloaded).

Reads `transcript, language, gender, state, district` from every Hindi and English parquet file of
ARTPARK-IISc/Vaani-transcription-part (column projection over HTTP), and classifies each clip:
  hi     : Devanagari words only, no English
  hi-en  : Devanagari + English words (Vaani marks English as `देवनागरी {latin}`; bare Latin words also count)
  en     : >= 80 % of words English
  other  : contains another Indic script (Telugu, Bengali, ...)
  empty  : no words after removing tags
Hours are EXACT: the audio file name ends with the segment start/end in ms (`..._0_9100.wav` = 9.1 s; checked against
the WAV byte size). Files are opened with a 64 KB block size so only the small text column chunks are fetched.
Output: experiments/v2/vaani_survey/{summary.json, samples.tsv}. HF_TOKEN read from .env, never printed.
"""
import collections
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "experiments" / "v2" / "vaani_survey"
REPO = "datasets/ARTPARK-IISc/Vaani-transcription-part/audio"
CARD_HOURS = {"Hindi": 1003.78, "English": 22.46}
COLS = ["transcript", "language", "gender", "state", "district", "audio.path"]
DUR = re.compile(r"_(\d+)_(\d+)\.wav$")  # segment start_ms, end_ms

TAG = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")
BRACE = re.compile(r"(\S+)\s*\{([^{}]*)\}")
DEV = re.compile(r"[ऀ-ॿ]")
LAT = re.compile(r"[A-Za-z]")
OTHER_INDIC = re.compile(r"[ঀ-෿]")  # Bengali .. Sinhala (excludes Devanagari)


def classify(text):
    t = TAG.sub(" ", text)
    n_braced = len(BRACE.findall(t))
    t_latin = BRACE.sub(lambda m: m.group(2), t)  # replace Devanagari spelling by the Latin one
    words = [w for w in re.split(r"\s+", t_latin.replace("--", " ")) if re.search(r"\w", w)]
    if not words:
        return "empty", 0, 0, t_latin
    if OTHER_INDIC.search(t_latin):
        return "other", len(words), 0, t_latin
    en = sum(1 for w in words if LAT.search(w) and not DEV.search(w))
    share = en / len(words)
    if en == 0:
        c = "hi"
    elif share >= 0.8:
        c = "en"
    else:
        c = "hi-en"
    return c, len(words), n_braced, t_latin


def main():
    tok = [l.split("=", 1)[1].strip().strip('"') for l in open(PROJECT / ".env") if l.startswith("HF_TOKEN=")][0]
    fs = HfFileSystem(token=tok)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    summary, samples = {}, []
    for lang in ("Hindi", "English"):
        files = sorted(fs.glob(f"{REPO}/{lang}/*.parquet"))
        clips, words = collections.Counter(), collections.Counter()
        districts = collections.defaultdict(collections.Counter)
        gender = collections.defaultdict(collections.Counter)
        split_clips = collections.Counter()
        res = collections.defaultdict(list)
        t0 = time.time()
        hours, bad_dur = collections.Counter(), 0

        def load(f):
            return f, pq.ParquetFile(fs.open(f, block_size=64 * 1024)).read(columns=COLS).to_pylist()

        with ThreadPoolExecutor(8) as ex:
            for i, (f, rows) in enumerate(ex.map(load, files)):
                split = Path(f).name.split("-")[0]
                for r in rows:
                    c, nw, _, clean = classify(r["transcript"] or "")
                    m = DUR.search((r.get("audio") or {}).get("path") or "")
                    if m:
                        hours[c] += (int(m.group(2)) - int(m.group(1))) / 3.6e6
                    else:
                        bad_dur += 1
                    clips[c] += 1
                    words[c] += nw
                    split_clips[split] += 1
                    districts[c][r["district"]] += 1
                    gender[c][r["gender"]] += 1
                    if len(res[c]) < 15:
                        res[c].append((r["district"], r["transcript"][:300], clean[:300]))
                    elif rng.random() < 0.002:
                        res[c][rng.randrange(15)] = (r["district"], r["transcript"][:300], clean[:300])
                if i % 20 == 0:
                    print(f"{lang} {i + 1}/{len(files)} files, {sum(clips.values())} clips, {time.time() - t0:.0f}s", flush=True)
        tw = sum(words.values()) or 1
        summary[lang] = {
            "files": len(files),
            "clips": dict(clips),
            "split_clips": dict(split_clips),
            "hours": {c: round(h, 2) for c, h in hours.items()},
            "total_hours": round(sum(hours.values()), 2),
            "card_hours": CARD_HOURS[lang],
            "clips_without_duration": bad_dur,
            "districts": {c: len(d) for c, d in districts.items()},
            "top_districts": {c: d.most_common(5) for c, d in districts.items()},
            "gender": {c: dict(g) for c, g in gender.items()},
        }
        for c, lst in res.items():
            for d, raw, clean in lst:
                samples.append((lang, c, d, raw.replace("\t", " "), clean.replace("\t", " ")))
        print(json.dumps(summary[lang], ensure_ascii=False), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / "samples.tsv", "w", encoding="utf-8") as fh:
        fh.write("folder\tclass\tdistrict\traw\tlatinised\n")
        for s in samples:
            fh.write("\t".join(s) + "\n")
    print("written", OUT)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
