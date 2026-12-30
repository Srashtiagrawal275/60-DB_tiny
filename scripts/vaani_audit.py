"""Vaani audit + balanced selection (owner instruction 2026-12-14). NO training, NO packing, NO model/recipe changes.

Source: HF ARTPARK-IISc/Vaani-transcription-part, folders audio/Hindi and audio/English (CC BY 4.0, gated; terms
accepted by the owner). Everything goes to NEW locations only:
  experiments/vaani/                      manifests, audit tables, reports (this script refuses to overwrite)
  C:/STT-60db-data-c/raw/vaani_v1/        original WAV bytes of the downloaded candidate clips (byte-identical)
  exports/vaani_samples/                  60 listening samples (20 per language) + review sheet
D8a, V2 and every existing training list / packed set are never read for writing.

Steps (run in order; each writes its own outputs):
  audit   all rows of both folders, text + filename only (64 KB reads, no audio): parse speaker / recording / segment
          from the file name, clean the transcript, classify hi / hinglish / en, apply TEXT rules -> metadata_all.jsonl.gz
  select  Vaani TRAIN split only; candidate pool per language = 1.6 x target, row groups sampled across districts
          (audio is stored per row group, so this bounds the download), per-speaker cap -> candidates.jsonl
  fetch   download ONLY the candidate row groups' audio, keep the selected clips' original WAV bytes, AUDIO rules
          (header, duration, clipping, SNR, speech activity, speaking rate, CTC feasibility, duplicate audio)
  final   balanced 10 h + 10 h + 10 h from QC-passed clips (speaker + district caps), 60 listening samples, reports

Speaker ID: file name = IISc_VaaniProject_{vendor}_{State}_{District}_{SpeakerID}_{RecordingID}_{Image...}_{start}_{end}.wav
(state/district checked against the metadata columns); speaker key = vendor/state/district/SpeakerID.
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.text.normalize import normalize_for_asr  # noqa: E402

OUT = ROOT / "experiments" / "vaani"
RAW = Path("C:/STT-60db-data-c/raw/vaani_v1")
EXPORT = ROOT / "exports" / "vaani_samples"
REPO = "datasets/ARTPARK-IISc/Vaani-transcription-part/audio"
FOLDERS = ("Hindi", "English")
TARGET_H = 10.0
SEED = 20261214
COLS = ["transcript", "language", "gender", "state", "district", "audio.path"]

TAG = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")
BAD_TAG = re.compile(r"unknown_segment|unintelligible|inaudible|foreign|other_lang", re.I)
BG_SPEECH = re.compile(r"<\s*/?\s*(people|child|children|person|man|woman)[ _]?(talking|speaking|speech)", re.I)
BRACE = re.compile(r"\{([^{}]*)\}")
DEV = re.compile(r"[\u0900-\u097F]")
LAT = re.compile(r"[A-Za-z]")
OTHER_INDIC = re.compile(r"[\u0980-\u0DFF]")
FNAME = re.compile(r"^IISc_VaaniProject_([A-Za-z]+)_([^_]+)_([^_]+)_([^_]+)_([^_]+)_(.+)_(\d+)_(\d+)\.wav$")


# ----------------------------------------------------------------------------------------------- text
def clean_transcript(raw, folder):
    """-> dict(text, flags, n_en, n_hi, n_braced). text = training target (tn-v1), English words in Latin."""
    flags = []
    t = raw or ""
    if BAD_TAG.search(t):
        flags.append("unintelligible_or_other_language")
    if BG_SPEECH.search(t):
        flags.append("background_speech_tag")
    if t.count("{") != t.count("}") or t.count("<") != t.count(">") or t.count("[") != t.count("]"):
        flags.append("malformed_markup")
    t = TAG.sub(" ", t)
    body = t.strip()
    if re.search(r"(--|—|–)\s*$", body):
        flags.append("incomplete_end")
    elif "--" in body:
        flags.append("false_start_mid")
    # replace the Devanagari spelling before each {latin} by the Latin words (as many tokens as the brace has words)
    out, pos, n_braced = [], 0, 0
    for m in BRACE.finditer(t):
        seg = t[pos:m.start()].split()
        k = max(1, len(m.group(1).split()))
        prev = seg[-k:] if len(seg) >= k else seg
        if not prev or not all(DEV.search(w) for w in prev) or not m.group(1).strip():
            flags.append("brace_without_devanagari")
        else:
            seg = seg[:-k]
        out.extend(seg)
        out.extend(m.group(1).split())
        n_braced += len(m.group(1).split())
        pos = m.end()
    out.extend(t[pos:].split())
    s = " ".join(out).replace("--", " ")
    text = normalize_for_asr(s.replace("\u2019", "'").replace("\u2018", "'"))
    words = text.split()
    n_en = sum(1 for w in words if LAT.search(w) and not DEV.search(w))
    n_hi = sum(1 for w in words if DEV.search(w))
    if any(c.isdigit() for c in text):
        flags.append("digits")
    if OTHER_INDIC.search(text):
        flags.append("other_script")
    if re.search(r"[^\u0900-\u097fa-z' ]", text):
        flags.append("bad_chars")
    if any(LAT.search(w) and DEV.search(w) for w in words):
        flags.append("mixed_script_word")
    return {"text": text, "flags": sorted(set(flags)), "n_en": n_en, "n_hi": n_hi, "n_words": len(words),
            "n_braced": n_braced}


def lang_class(folder, c):
    if c["n_words"] == 0:
        return "empty"
    if "other_script" in c["flags"]:
        return "other"
    if folder == "English":
        return "en" if c["n_hi"] == 0 else "en_folder_non_english"
    if c["n_en"] == 0:
        return "hi"
    share = c["n_en"] / c["n_words"]
    if share >= 0.8:
        return "hi_folder_english"
    return "hinglish" if c["n_en"] >= 2 else "hinglish_light"   # genuine code-switching = >= 2 English words


TEXT_REJECT = ["unintelligible_or_other_language", "incomplete_end", "malformed_markup", "brace_without_devanagari",
               "digits", "other_script", "bad_chars", "mixed_script_word"]
TARGET_CLASS = {"hi": "hi", "hinglish": "hi-en", "en": "en"}


def text_reject(r):
    if r["cls"] not in TARGET_CLASS:
        return "class_" + r["cls"]
    for f in TEXT_REJECT:
        if f in r["flags"]:
            return f
    if not 1.0 <= r["dur"] <= 20.0:
        return "duration"
    if r["parse_ok"] is False:
        return "filename_parse"
    cps = len(r["text"].replace(" ", "")) / max(r["dur"], 0.1)
    if not 3.0 <= cps <= 25.0:
        return "speaking_rate_total"
    return None


# ----------------------------------------------------------------------------------------------- helpers
def hf_fs():
    from huggingface_hub import HfFileSystem
    tok = [l.split("=", 1)[1].strip().strip('"') for l in open(ROOT / ".env") if l.startswith("HF_TOKEN=")][0]
    return HfFileSystem(token=tok)


def guard_new(*paths):
    for p in paths:
        if Path(p).exists():
            sys.exit(f"refusing to overwrite {p}")


def write_json(p, obj):
    guard_new(p)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def read_meta():
    with gzip.open(OUT / "metadata_all.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def pct(xs, qs=(0, 5, 25, 50, 75, 95, 100)):
    if not xs:
        return {}
    a = np.asarray(xs, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 2) for q in qs}


# ----------------------------------------------------------------------------------------------- audit
def cmd_audit(_):
    import pyarrow.parquet as pq
    OUT.mkdir(parents=True, exist_ok=True)
    guard_new(OUT / "metadata_all.jsonl.gz")
    fs = hf_fs()
    tmp = OUT / "metadata_all.jsonl.gz.part"
    n = 0
    t0 = time.time()
    with gzip.open(tmp, "wt", encoding="utf-8") as fo:
        for folder in FOLDERS:
            files = sorted(fs.glob(f"{REPO}/{folder}/*.parquet"))

            def load(f):
                pf = pq.ParquetFile(fs.open(f, block_size=64 * 1024))
                rows, rg_of = pf.read(columns=COLS).to_pylist(), []
                for g in range(pf.metadata.num_row_groups):
                    rg_of += [g] * pf.metadata.row_group(g).num_rows
                return f, rows, rg_of

            with ThreadPoolExecutor(8) as ex:
                for i, (f, rows, rg_of) in enumerate(ex.map(load, files)):
                    split = Path(f).name.split("-")[0]
                    for j, r in enumerate(rows):
                        path = (r.get("audio") or {}).get("path") or ""
                        m = FNAME.match(path)
                        st, en_ = (int(m.group(7)), int(m.group(8))) if m else (0, 0)
                        parse_ok = bool(m) and m.group(2).lower() == (r["state"] or "").replace(" ", "").lower() \
                            and m.group(3).lower() == (r["district"] or "").replace(" ", "").lower()
                        c = clean_transcript(r["transcript"], folder)
                        rec = {
                            "id": f"vaani:{path}", "folder": folder, "split": split, "file": Path(f).name,
                            "row": j, "row_group": rg_of[j], "audio_path": path,
                            "vendor": m.group(1) if m else None,
                            "speaker": f"{m.group(1)}/{m.group(2)}/{m.group(3)}/{m.group(4)}" if m else None,
                            "recording": m.group(5) if m else None, "image": m.group(6) if m else None,
                            "seg_start_ms": st, "seg_end_ms": en_, "dur": round((en_ - st) / 1000, 3),
                            "parse_ok": parse_ok, "state": r["state"], "district": r["district"],
                            "gender": r["gender"], "language_field": r["language"],
                            "raw_transcript": r["transcript"], **c,
                        }
                        rec["cls"] = lang_class(folder, c)
                        rec["text_reject"] = text_reject(rec)
                        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        n += 1
                    if i % 25 == 0:
                        print(f"{folder} {i + 1}/{len(files)} files, {n} rows, {time.time() - t0:.0f}s", flush=True)
    tmp.rename(OUT / "metadata_all.jsonl.gz")
    print("rows", n)
    summarize_audit()


def summarize_audit():
    rows = read_meta()
    S = {"rows": len(rows), "by_folder": {}}
    for folder in FOLDERS:
        R = [r for r in rows if r["folder"] == folder]
        cls_h, cls_n = collections.Counter(), collections.Counter()
        rej_h, rej_n = collections.Counter(), collections.Counter()
        usable = collections.defaultdict(lambda: collections.Counter())
        spk_all, spk_usable = collections.defaultdict(set), collections.defaultdict(set)
        dist_usable = collections.defaultdict(collections.Counter)
        durs = collections.defaultdict(list)
        flags = collections.Counter()
        lang_field = collections.Counter(r["language_field"] for r in R)
        parse_fail = sum(1 for r in R if not r["parse_ok"])
        for r in R:
            cls_h[r["cls"]] += r["dur"] / 3600
            cls_n[r["cls"]] += 1
            spk_all[r["cls"]].add(r["speaker"])
            for f in r["flags"]:
                flags[f] += 1
            if r["text_reject"]:
                rej_h[(r["cls"], r["text_reject"])] += r["dur"] / 3600
                rej_n[(r["cls"], r["text_reject"])] += 1
            else:
                L = TARGET_CLASS[r["cls"]]
                usable[L][r["split"]] += r["dur"] / 3600
                spk_usable[L].add(r["speaker"])
                dist_usable[L][r["district"]] += r["dur"] / 3600
                durs[L].append(r["dur"])
        S["by_folder"][folder] = {
            "language_field_values": dict(lang_field), "filename_parse_failures": parse_fail,
            "class_hours": {k: round(v, 2) for k, v in cls_h.items()}, "class_clips": dict(cls_n),
            "class_speakers": {k: len(v) for k, v in spk_all.items()},
            "flag_clips": dict(flags),
            "text_rejections": [{"class": c, "reason": w, "clips": rej_n[(c, w)], "hours": round(h, 2)}
                                for (c, w), h in sorted(rej_h.items(), key=lambda x: -x[1])],
            "usable_hours_by_split": {L: {s: round(h, 2) for s, h in v.items()} for L, v in usable.items()},
            "usable_hours_total": {L: round(sum(v.values()), 2) for L, v in usable.items()},
            "usable_speakers": {L: len(v) for L, v in spk_usable.items()},
            "usable_districts": {L: len(v) for L, v in dist_usable.items()},
            "usable_duration_s": {L: pct(v) for L, v in durs.items()},
        }
    # speaker overlap between Vaani splits (usable clips)
    sp = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        if not r["text_reject"]:
            sp[TARGET_CLASS[r["cls"]]][r["split"]].add(r["speaker"])
    S["speaker_overlap_train_vs_test_validation"] = {
        L: len(d["train"] & (d["test"] | d["validation"])) for L, d in sp.items()}
    # hinglish depth (all hindi-folder hinglish + light, before text rules)
    depth = collections.Counter()
    for r in rows:
        if r["cls"] in ("hinglish", "hinglish_light"):
            k = "1" if r["n_en"] == 1 else "2-3" if r["n_en"] <= 3 else "4-6" if r["n_en"] <= 6 else "7+"
            depth[k] += r["dur"] / 3600
    S["hinglish_english_words_per_clip_hours"] = {k: round(v, 1) for k, v in sorted(depth.items())}
    p = OUT / "audit_summary.json"
    if p.exists():
        p.rename(OUT / f"audit_summary_SUPERSEDED_{int(time.time())}.json")
    p.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    # district table (usable hours per language)
    dist = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        if not r["text_reject"]:
            dist[(r["state"], r["district"])][TARGET_CLASS[r["cls"]]] += r["dur"] / 3600
    with open(OUT / "district_usable_hours.tsv", "w", encoding="utf-8") as f:
        f.write("state\tdistrict\thi_h\thinglish_h\ten_h\n")
        for (s, d), c in sorted(dist.items(), key=lambda x: -sum(x[1].values())):
            f.write(f"{s}\t{d}\t{c['hi']:.2f}\t{c['hi-en']:.2f}\t{c['en']:.2f}\n")
    print(json.dumps(S, ensure_ascii=False)[:3000])


# ----------------------------------------------------------------------------------------------- select
SPK_CAP_S = {"hi": 240, "hi-en": 240, "en": 900}       # per-speaker seconds in the candidate pool
OVERSAMPLE = 1.6


def cmd_select(_):
    rows = read_meta()
    guard_new(OUT / "candidates.jsonl")
    rng = random.Random(SEED)
    ok = [r for r in rows if not r["text_reject"] and r["split"] == "train"]
    for r in ok:
        r["L"] = TARGET_CLASS[r["cls"]]
    cand = []
    plan = {}
    for L in ("hi", "hi-en", "en"):
        P = [r for r in ok if r["L"] == L]
        groups = collections.defaultdict(list)
        for r in P:
            groups[(r["file"], r["row_group"])].append(r)
        # round-robin over districts so that the pool is spread geographically; groups shuffled with the seed
        by_d = collections.defaultdict(list)
        for g, rs in groups.items():
            by_d[collections.Counter(x["district"] for x in rs).most_common(1)[0][0]].append(g)
        for d in by_d:
            rng.shuffle(by_d[d])
        order, ds = [], sorted(by_d)
        rng.shuffle(ds)
        while any(by_d[d] for d in ds):
            for d in ds:
                if by_d[d]:
                    order.append(by_d[d].pop())
        spk = collections.Counter()
        hours, took_groups = 0.0, 0
        for g in order:
            if hours >= TARGET_H * OVERSAMPLE:
                break
            took = 0
            rs = groups[g][:]
            rng.shuffle(rs)
            for r in rs:
                if spk[r["speaker"]] + r["dur"] > SPK_CAP_S[L]:
                    continue
                spk[r["speaker"]] += r["dur"]
                hours += r["dur"] / 3600
                cand.append(r)
                took += 1
            took_groups += took > 0
        plan[L] = {"pool_hours": round(sum(r["dur"] for r in P) / 3600, 2), "candidate_hours": round(hours, 2),
                   "row_groups": took_groups, "speakers": len(spk)}
    with open(OUT / "candidates.jsonl", "w", encoding="utf-8") as f:
        for r in cand:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rgs = {(r["folder"], r["file"], r["row_group"]) for r in cand}
    plan["row_groups_to_download"] = len(rgs)
    write_json(OUT / "select_plan.json", plan)
    print(json.dumps(plan, indent=1))


# ----------------------------------------------------------------------------------------------- fetch + audio QC
def cmd_fetch(_):
    import pyarrow.parquet as pq
    import soundfile as sf
    import types
    try:
        import soxr  # noqa: F401
    except ImportError:  # system Python has no soxr; v2_pack only needs it for resampling, qc() does not use it
        stub = types.ModuleType("soxr")

        def _no_resample(*a, **k):
            raise RuntimeError("non-16 kHz Vaani clip found and soxr is not installed; stop and install soxr")
        stub.resample = _no_resample
        sys.modules["soxr"] = stub
    from iv_quality_score import score
    from v2_pack import qc
    guard_new(OUT / "candidates_qc.jsonl")
    cand = [json.loads(l) for l in open(OUT / "candidates.jsonl", encoding="utf-8")]
    need = collections.defaultdict(dict)
    for r in cand:
        need[(r["folder"], r["file"], r["row_group"])][r["row"]] = r
    fs = hf_fs()
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "candidates_qc.jsonl.part"
    seen_hash = {}
    t0, done, nbytes = time.time(), 0, 0

    def load(key):
        folder, file, g = key
        pf = pq.ParquetFile(fs.open(f"{REPO}/{folder}/{file}", block_size=1024 * 1024))
        start = sum(pf.metadata.row_group(i).num_rows for i in range(g))
        tab = pf.read_row_group(g, columns=["audio"]).to_pylist()
        return key, start, tab

    with open(tmp, "w", encoding="utf-8") as fo, ThreadPoolExecutor(6) as ex:
        for key, start, tab in ex.map(load, sorted(need)):
            for row, r in need[key].items():
                a = tab[row - start]["audio"]
                b = a["bytes"]
                nbytes += len(b)
                assert a["path"] == r["audio_path"], (a["path"], r["audio_path"])
                d = RAW / r["L"] / r["audio_path"]
                d.parent.mkdir(parents=True, exist_ok=True)
                if not d.exists():
                    d.write_bytes(b)
                h = hashlib.sha256(b).hexdigest()
                x, sr = sf.read(io.BytesIO(b), dtype="int16", always_2d=True)
                info = sf.info(io.BytesIO(b))
                r.update({"wav": str(d), "sha256": h, "sr": sr, "channels": x.shape[1], "subtype": info.subtype,
                          "header_dur": round(len(x) / sr, 3)})
                pcm = x.mean(1).astype(np.int16) if x.shape[1] > 1 else x[:, 0]
                if sr != 16000:
                    soxr = sys.modules["soxr"]
                    pcm = np.clip(np.round(soxr.resample(pcm.astype(np.float32) / 32768, sr, 16000, quality="HQ")
                                           * 32767), -32768, 32767).astype(np.int16)
                snr, act, floor, dsil, hf = score(pcm)
                r.update({"snr_db": round(snr, 2), "active_frac": round(act, 3), "floor_dbfs": round(floor, 2),
                          "clip_frac": round(float((np.abs(pcm.astype(np.int32)) >= 32767).mean()), 5)})
                rej = None
                if h in seen_hash:
                    rej = "duplicate_audio"
                elif abs(r["header_dur"] - r["dur"]) > 0.15:
                    rej = "duration_mismatch_header_vs_filename"
                elif snr < 15.0:
                    rej = "snr_below_15db"
                elif act < 0.25:
                    rej = "speech_activity_below_25pct"
                else:
                    rej = qc(pcm, r["text"], "latin" if r["L"] == "en" else "devanagari")
                seen_hash.setdefault(h, r["id"])
                r["audio_reject"] = rej
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            done += 1
            if done % 25 == 0:
                print(f"{done}/{len(need)} row groups, {nbytes / 1e9:.2f} GB fetched, {time.time() - t0:.0f}s",
                      flush=True)
    tmp.rename(OUT / "candidates_qc.jsonl")
    print("done", done, "row groups", round(nbytes / 1e9, 2), "GB of selected audio")


# ----------------------------------------------------------------------------------------------- final
FINAL_SPK_CAP_S = {"hi": 180, "hi-en": 180, "en": 600}
DISTRICT_CAP = 0.06    # no district > 6 % of a language's hours


def cmd_final(_):
    import shutil
    guard_new(OUT / "proposed_train_manifest.jsonl", EXPORT)
    C = [json.loads(l) for l in open(OUT / "candidates_qc.jsonl", encoding="utf-8")]
    rng = random.Random(SEED + 1)
    final, report = [], {"audio_rejections": {}, "languages": {}}
    for L in ("hi", "hi-en", "en"):
        P = [r for r in C if r["L"] == L]
        rej = collections.Counter(r["audio_reject"] for r in P if r["audio_reject"])
        rej_h = collections.Counter()
        for r in P:
            if r["audio_reject"]:
                rej_h[r["audio_reject"]] += r["dur"] / 3600
        report["audio_rejections"][L] = {k: {"clips": v, "hours": round(rej_h[k], 2)} for k, v in rej.most_common()}
        good = [r for r in P if not r["audio_reject"]]
        rng.shuffle(good)
        spk, dist, hours, sel = collections.Counter(), collections.Counter(), 0.0, []
        for r in good:
            if hours >= TARGET_H:
                break
            if spk[r["speaker"]] + r["dur"] > FINAL_SPK_CAP_S[L]:
                continue
            if dist[r["district"]] + r["dur"] / 3600 > DISTRICT_CAP * TARGET_H and L != "en":
                continue
            spk[r["speaker"]] += r["dur"]
            dist[r["district"]] += r["dur"] / 3600
            hours += r["dur"] / 3600
            sel.append(r)
        final += sel
        g = collections.Counter(r["gender"] for r in sel)
        report["languages"][L] = {
            "candidate_hours": round(sum(r["dur"] for r in P) / 3600, 2),
            "qc_passed_hours": round(sum(r["dur"] for r in good) / 3600, 2),
            "selected_hours": round(hours, 2), "selected_clips": len(sel), "speakers": len(spk),
            "districts": len(dist), "states": len({r["state"] for r in sel}),
            "gender_hours": {k: round(sum(r["dur"] for r in sel if r["gender"] == k) / 3600, 2) for k in g},
            "duration_s": pct([r["dur"] for r in sel]), "snr_db": pct([r["snr_db"] for r in sel]),
            "active_frac": pct([r["active_frac"] for r in sel]),
            "english_words_per_clip": pct([r["n_en"] for r in sel]),
            "max_speaker_min": round(max(spk.values()) / 60, 2) if spk else 0,
            "max_district_share_pct": round(100 * max(dist.values()) / max(hours, 1e-9), 1) if dist else 0,
            "target_met": hours >= TARGET_H - 0.05,
        }
    keep = ["id", "L", "split", "folder", "file", "row_group", "row", "audio_path", "wav", "sha256", "vendor",
            "speaker", "recording", "image", "seg_start_ms", "seg_end_ms", "dur", "state", "district", "gender",
            "language_field", "raw_transcript", "text", "flags", "n_en", "n_hi", "n_braced", "cls", "sr", "channels",
            "subtype", "header_dur", "snr_db", "active_frac", "floor_dbfs", "clip_frac"]
    with open(OUT / "proposed_train_manifest.jsonl", "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps({k: r.get(k) for k in keep}, ensure_ascii=False) + "\n")
    # 60 listening samples: 20 per language, stratified over districts
    EXPORT.mkdir(parents=True)
    rows = []
    for L in ("hi", "hi-en", "en"):
        sel = [r for r in final if r["L"] == L]
        by_d = collections.defaultdict(list)
        for r in sel:
            by_d[r["district"]].append(r)
        ds = sorted(by_d)
        rng.shuffle(ds)
        picks = []
        while len(picks) < 20 and any(by_d.values()):
            for d in ds:
                if by_d[d] and len(picks) < 20:
                    picks.append(by_d[d].pop(rng.randrange(len(by_d[d]))))
        for i, r in enumerate(picks, 1):
            name = f"{L}_{i:02d}.wav"
            (EXPORT / L).mkdir(exist_ok=True)
            shutil.copyfile(r["wav"], EXPORT / L / name)
            rows.append((L, f"{L}/{name}", r))
    with open(EXPORT / "review.tsv", "w", encoding="utf-8") as f:
        f.write("lang\tfile\tdecision(ACCEPT/REJECT/CORRECT)\tnotes\tdur_s\tsnr_db\tdistrict\tstate\tgender\tspeaker\t"
                "original_transcript\ttraining_text\tid\n")
        for L, fn, r in rows:
            f.write("\t".join([L, fn, "", "", str(r["dur"]), str(r["snr_db"]), r["district"], r["state"], r["gender"],
                               r["speaker"], r["raw_transcript"].replace("\t", " "), r["text"], r["id"]]) + "\n")
    import html
    with open(EXPORT / "review.html", "w", encoding="utf-8") as f:
        f.write("<meta charset='utf-8'><style>body{font-family:sans-serif}td{vertical-align:top;padding:4px;"
                "border-bottom:1px solid #ccc}</style><h2>Vaani listening review (60 clips)</h2><table>"
                "<tr><th>#</th><th>audio</th><th>original transcript</th><th>training text</th><th>info</th></tr>")
        for L, fn, r in rows:
            f.write(f"<tr><td>{fn}</td><td><audio controls preload=none src='{fn}'></audio></td>"
                    f"<td>{html.escape(r['raw_transcript'])}</td><td>{html.escape(r['text'])}</td>"
                    f"<td>{r['dur']} s, SNR {r['snr_db']} dB<br>{html.escape(r['district'])}, {html.escape(r['state'])}"
                    f"<br>{r['gender']}, {r['speaker']}</td></tr>")
        f.write("</table>")
    write_json(OUT / "final_report.json", report)
    sha = hashlib.sha256((OUT / "proposed_train_manifest.jsonl").read_bytes()).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("manifest sha256", sha)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["audit", "summarize", "select", "fetch", "final"])
    a = ap.parse_args()
    {"audit": cmd_audit, "summarize": lambda _: summarize_audit(), "select": cmd_select, "fetch": cmd_fetch,
     "final": cmd_final}[a.step](a)
