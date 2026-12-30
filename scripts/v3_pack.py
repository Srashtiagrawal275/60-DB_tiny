"""V3 (balanced shared-source) packing (owner 2026-12-14: "go with option A and start packing"). No training.

Packs the owner-reviewed manifests into NEW packed sets with the existing V2 writer (scripts/v2_pack.py Writer: same
16 kHz int16 format, same per-clip QC, refuses to overwrite), verifies every packed clip bit-for-bit against its raw
WAV, and only then deletes the verified raw duplicates (option A; candidate clips that were not selected are kept).
Index-only lists (small jsonl, no audio) on D: tie the sets together; nothing existing is modified.

Audio sets (C:/STT-60db-data-c/packed/):
  v3_vaani_train    experiments/vaani/proposed_train_manifest_v2.jsonl (owner review: 59/60 accepted, en_09 dropped)
  v3_vaani_eval     experiments/vaani/eval/proposed_eval_manifest_v2.jsonl (Vaani TEST split, 1 h per language)
  v3_nisp_hi_train  experiments/nisp_hi_align/proposed_train_manifest.jsonl, language hi
  v3_nisp_hi_eval   experiments/nisp_hi_align/proposed_eval_manifest.jsonl, language hi
Index lists (D:/STT-60db-data/packed/):
  v3_gate_train     v3_vaani_train + v3_nisp_hi_train + NISP English of the same speakers (v2_en_nisp)
                    + balanced MUCS (experiments/mucs_balanced, audio in v1_train)
  v3_eval_vaani     v3_vaani_eval
  v3_eval_nisp      v3_nisp_hi_eval + NISP English of the same test speakers (v2_en_nisp)
Leakage rule (as V2 R4): a training clip whose text equals any evaluation transcript, or whose speaker is in an
evaluation set, is removed from v3_gate_train (listed in experiments/v3/leakage_removed.jsonl).
"""
import collections
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("soxr", types.ModuleType("soxr"))  # all inputs are already 16 kHz; Writer.add never resamples
import v2_pack  # noqa: E402

PC = Path("C:/STT-60db-data-c/packed")
PD = Path("D:/STT-60db-data/packed")
EXP = ROOT / "experiments" / "v3"
RAW_VAANI = [Path("C:/STT-60db-data-c/raw/vaani_v1"), Path("C:/STT-60db-data-c/raw/vaani_v1_eval"),
             Path("C:/STT-60db-data-c/raw/vaani_v1_eval_en1h")]
V2_EVAL = ["v1_val", "v1_val_clean", "v1_test_svarah", "v1_test_kathbath", "v1_test_lahaja", "v1_test_mucs",
           "v1_test_pilot", "v1_cv27_india_dev", "v1_cv27_hi_test", "pilot_v2_val", "v2_mon_nisp_en"]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def vaani_item(r):
    return {"id": r["id"], "language": r["L"], "source": f"vaani_{r['L']}", "group": f"vaani-spk:{r['speaker']}",
            "raw_text": r["raw_transcript"], "text": r["text"], "gender": r["gender"], "state": r["state"],
            "district": r["district"], "vendor": r["vendor"], "recording": r["recording"], "image": r["image"],
            "vaani_split": r["split"], "vaani_file": r["file"], "vaani_row": r["row"], "orig_audio": r["audio_path"],
            "orig_sha256": r["sha256"], "raw_wav": r["wav"]}


def nisp_item(r):
    return {"id": r["id"], "language": "hi", "source": "nisp_hi", "group": f"nisp-speaker:{r['speaker']}",
            "raw_text": r["raw_text"], "text": r["text"], "gender": r["gender"], "nisp_split": r["nisp_split"],
            "alignment": r["alignment"], "raw_wav": r["wav"]}


def pack(name, items, extra):
    w = v2_pack.Writer(name, "mixed")
    for it in items:
        x, sr = sf.read(it["raw_wav"], dtype="int16", always_2d=True)
        assert sr == 16000 and x.shape[1] == 1, (it["id"], sr, x.shape)
        w.script = "latin" if it["language"] == "en" else "devanagari"
        w.add(it, x[:, 0].copy())
    w.close(extra)
    return jl(PC / f"{name}.jsonl")


def verify(name):
    pcm = np.memmap(PC / f"{name}.pcm", dtype="<i2", mode="r")
    bad = 0
    for it in jl(PC / f"{name}.jsonl"):
        x, _ = sf.read(it["raw_wav"], dtype="int16")
        if not np.array_equal(pcm[it["offset"]: it["offset"] + it["n"]], x):
            bad += 1
    del pcm
    return bad


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    EXP.mkdir(parents=True, exist_ok=True)
    names = ["v3_vaani_train", "v3_vaani_eval", "v3_nisp_hi_train", "v3_nisp_hi_eval"]
    for n in names:
        assert not (PC / f"{n}.pcm").exists(), f"{n} exists; refusing to overwrite"
    for n in ("v3_gate_train", "v3_eval_vaani", "v3_eval_nisp"):
        assert not (PD / f"{n}.jsonl").exists(), f"{n} exists; refusing to overwrite"
    log = {"started": time.strftime("%Y-%m-%d %H:%M")}
    src = {
        "v3_vaani_train": [vaani_item(r) for r in jl(ROOT / "experiments/vaani/proposed_train_manifest_v2.jsonl")],
        "v3_vaani_eval": [vaani_item(r) for r in jl(ROOT / "experiments/vaani/eval/proposed_eval_manifest_v2.jsonl")],
        "v3_nisp_hi_train": [nisp_item(r) for r in jl(ROOT / "experiments/nisp_hi_align/proposed_train_manifest.jsonl")
                             if r["language"] == "hi"],
        "v3_nisp_hi_eval": [nisp_item(r) for r in jl(ROOT / "experiments/nisp_hi_align/proposed_eval_manifest.jsonl")
                            if r["language"] == "hi"],
    }
    packed, deleted_bytes = {}, 0
    for n in names:
        extra = {"source": "Vaani (ARTPARK-IISc/Vaani-transcription-part, CC BY 4.0)" if "vaani" in n
                 else "NISP (iiscleap/NISP-Dataset, CC BY 4.0), Hindi aligned by scripts/nisp_hi_align_check.py",
                 "manifest_owner_reviewed": True, "script_v3": "scripts/v3_pack.py"}
        t0 = time.time()
        packed[n] = pack(n, src[n], extra)
        bad = verify(n)
        log[n] = {"input_clips": len(src[n]), "packed_clips": len(packed[n]),
                  "hours": round(sum(i["n"] for i in packed[n]) / 16000 / 3600, 3), "verify_mismatches": bad,
                  "minutes": round((time.time() - t0) / 60, 1)}
        print(n, log[n], flush=True)
        assert bad == 0, f"{n}: {bad} clips differ from raw WAV - stopping, nothing deleted"
        if "vaani" in n:  # option A: delete only raw WAVs that are verified bit-identical inside the packed set
            for it in packed[n]:
                p = Path(it["raw_wav"])
                if p.exists() and any(str(p).replace("\\", "/").startswith(str(b).replace("\\", "/")) for b in RAW_VAANI):
                    deleted_bytes += p.stat().st_size
                    p.unlink()
    log["raw_vaani_wav_deleted_GB"] = round(deleted_bytes / 1e9, 3)
    # ---------------- index lists ----------------
    sp = lambda n: str(PC / n).replace("\\", "/")  # noqa: E731
    en_nisp = {it["id"]: it for it in jl(PC / "v2_en_nisp.jsonl")}
    nisp_tr = jl(ROOT / "experiments/nisp_hi_align/proposed_train_manifest.jsonl")
    nisp_ev = jl(ROOT / "experiments/nisp_hi_align/proposed_eval_manifest.jsonl")
    mucs = jl(ROOT / "experiments/mucs_balanced/proposed_train_manifest.jsonl")
    train = [{**i, "pcm_set": sp("v3_vaani_train")} for i in packed["v3_vaani_train"]]
    train += [{**i, "pcm_set": sp("v3_nisp_hi_train")} for i in packed["v3_nisp_hi_train"]]
    train += [{**en_nisp[r["id"]], "pcm_set": sp("v2_en_nisp")} for r in nisp_tr if r["language"] == "en"]
    for r in mucs:
        it = {k: v for k, v in r.items() if k not in ("L", "dur")}
        it["language"] = r["L"]
        it.setdefault("pcm_set", "v1_train")
        train.append(it)
    ev_vaani = [{**i, "pcm_set": sp("v3_vaani_eval")} for i in packed["v3_vaani_eval"]]
    ev_nisp = [{**i, "pcm_set": sp("v3_nisp_hi_eval")} for i in packed["v3_nisp_hi_eval"]]
    ev_nisp += [{**en_nisp[r["id"]], "pcm_set": sp("v2_en_nisp")} for r in nisp_ev if r["language"] == "en"]
    # ---------------- leakage ----------------
    eval_text, eval_groups = set(), set()
    for n in V2_EVAL:
        for d in jl(PD / f"{n}.jsonl"):
            eval_text.add(d["text"]); eval_groups.add(d["group"])
    for d in ev_vaani + ev_nisp:
        eval_text.add(d["text"]); eval_groups.add(d["group"])
    kept, removed = [], []
    for it in train:
        why = "eval_speaker" if it["group"] in eval_groups else "eval_transcript" if it["text"] in eval_text else None
        (removed if why else kept).append({**it, "leak": why} if why else it)
    with open(EXP / "leakage_removed.jsonl", "w", encoding="utf-8") as f:
        for it in removed:
            f.write(json.dumps({k: it[k] for k in ("id", "language", "source", "group", "text", "leak")},
                               ensure_ascii=False) + "\n")
    for n, items in (("v3_gate_train", kept), ("v3_eval_vaani", ev_vaani), ("v3_eval_nisp", ev_nisp)):
        with open(PD / f"{n}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        h = collections.defaultdict(float)
        for it in items:
            h[f"{it['source']}|{it['language']}"] += it["n"] / 16000 / 3600
        meta = {"name": n, "index_only": True, "clips": len(items),
                "hours": round(sum(it["n"] for it in items) / 16000 / 3600, 3),
                "hours_by_source_language": {k: round(v, 3) for k, v in sorted(h.items())},
                "hours_by_language": {L: round(sum(it["n"] for it in items if it["language"] == L) / 16000 / 3600, 3)
                                      for L in ("hi", "hi-en", "en")},
                "pcm_sets": sorted({it["pcm_set"] for it in items}), "script": "scripts/v3_pack.py",
                "created": time.strftime("%Y-%m-%d %H:%M")}
        (PD / f"{n}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        log[n] = meta
        print(json.dumps(meta, ensure_ascii=False), flush=True)
    log["leakage_removed"] = dict(collections.Counter(f"{i['source']}|{i['leak']}" for i in removed))
    sha = {}
    for n in ("v3_gate_train", "v3_eval_vaani", "v3_eval_nisp"):
        sha[n] = hashlib.sha256((PD / f"{n}.jsonl").read_bytes()).hexdigest()
    for n in names:
        sha[n] = hashlib.sha256((PC / f"{n}.jsonl").read_bytes()).hexdigest()
    log["jsonl_sha256"] = sha
    (EXP / "pack_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print("leakage removed", log["leakage_removed"], "| raw WAV deleted GB", log["raw_vaani_wav_deleted_GB"])


if __name__ == "__main__":
    main()
