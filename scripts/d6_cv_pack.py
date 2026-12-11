"""D6 packing PROPOSAL for the Common Voice (CV) India-accent v2 audio (owner rule 2026-12-09: prepare, do NOT pack).

Default = DRY RUN: decodes every CV clip of the approved proposal (data/d6_cv/: 1,549 train + 400 dev), measures
the exact packed length, assigns offsets, and writes ONLY data/d6_cv/pack_plan.json. Nothing in packed/ is written.

--execute (ONLY after explicit owner approval) writes NEW files in <data_root>/packed/ and refuses to overwrite:
  v1_cv27_india_v2.pcm / .jsonl / .meta.json   CV audio, int16 LE 16 kHz mono (train clips first, then dev clips)
  v1_d6_cv_train.jsonl / .meta.json            index-only D6 training set: the 4,241 base items exactly as in
                                               v1_e2_train_clean (pcm_set v1_e2_train_clean, unchanged offsets)
                                               + 1,549 CV items (pcm_set v1_cv27_india_v2)
  v1_cv27_india_dev.jsonl / .meta.json         index-only CV monitoring set (never for training/selection)
Existing packed sets are only read; their sha256 is recorded before and verified after (--execute).

Audio conversion = the existing packing pipeline (scripts/phase3_pack_audio.py decode()): soundfile decode, mean to
mono, soxr HQ resample to 16 kHz, int16 = clip(round(x * 32767)). soxr is NOT installed in this machine's venvs;
--execute therefore requires soxr (owner approval to `pip install soxr`) unless --resampler torchaudio is approved.
The dry run uses torchaudio only to measure lengths (identical output length rule).
Usage: .venv310gpu/Scripts/python scripts/d6_cv_pack.py [--execute] [--resampler soxr|torchaudio]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
PROP = ROOT / "data/d6_cv"
CV_SET, TRAIN_SET, DEV_SET = "v1_cv27_india_v2", "v1_d6_cv_train", "v1_cv27_india_dev"


def resample(x, sr, how):
    if sr == SR:
        return x
    if how == "soxr":
        import soxr
        return soxr.resample(x, sr, SR, quality="HQ").astype(np.float32)
    import torch, torchaudio
    return torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()


def to_pcm(path, how):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = resample(wav.mean(axis=1), sr, how)
    return np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2"), sr


def sha(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--resampler", default="soxr", choices=["soxr", "torchaudio"])
    a = ap.parse_args()
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    man = [json.loads(l) for l in open(PROP / "d6_cv_train_manifest_PROPOSAL.jsonl", encoding="utf-8")]
    dev = [json.loads(l) for l in open(PROP / "cv_dev_PROPOSAL.jsonl", encoding="utf-8")]
    base = [it for it in man if it["pcm_set"] != CV_SET]
    cvtr = [it for it in man if it["pcm_set"] == CV_SET]
    how = a.resampler if a.execute else "torchaudio"
    new = [packed / f"{n}{e}" for n in (CV_SET, TRAIN_SET, DEV_SET) for e in (".jsonl", ".meta.json")] + [packed / f"{CV_SET}.pcm"]
    exists = [p.name for p in new if p.exists()]
    plan = {"mode": "EXECUTE" if a.execute else "DRY RUN (nothing written to packed/)", "resampler": how,
            "files_to_create": [p.name for p in new], "already_existing": exists}
    if a.execute:
        assert not exists, f"refusing to overwrite: {exists}"
        if how == "soxr":
            import soxr  # noqa: F401  (fails loudly if not installed)
        read_only = [packed / "v1_e2_train_clean.pcm", packed / "v1_e2_train_clean.jsonl"]
        plan["sha256_before"] = {p.name: sha(p) for p in read_only}
    off, mism, src_sr, cv_items = 0, [], set(), []
    fp = open(packed / f"{CV_SET}.pcm.tmp", "wb") if a.execute else None
    for part, L in (("train", cvtr), ("dev", dev)):
        for it in L:
            pcm, sr = to_pcm(it["audio_src"], how)
            src_sr.add(sr)
            if abs(len(pcm) - it["n"]) > 1:
                mism.append((it["id"], it["n"], len(pcm)))
            if fp:
                fp.write(pcm.tobytes())
            cv_items.append({**it, "offset": off, "n": int(len(pcm)), "cv_part": part})
            off += len(pcm)
    plan.update({"cv_clips": len(cv_items), "cv_train_clips": len(cvtr), "cv_dev_clips": len(dev),
                 "cv_hours": round(off / SR / 3600, 4), "pcm_bytes": off * 2, "source_sample_rates": sorted(src_sr),
                 "length_mismatches_vs_proposal_gt_1_sample": len(mism), "mismatch_examples": mism[:5],
                 "base_items_unchanged_from": "v1_e2_train_clean", "base_items": len(base),
                 "d6_train_items": len(base) + len(cvtr)})
    if a.execute:
        fp.close()
        (packed / f"{CV_SET}.pcm.tmp").replace(packed / f"{CV_SET}.pcm")
        own = [{k: v for k, v in it.items() if k not in ("pcm_set",)} for it in cv_items]
        tr = base + [{**it, "pcm_set": CV_SET} for it in cv_items if it["cv_part"] == "train"]
        dv = [{**it, "pcm_set": CV_SET} for it in cv_items if it["cv_part"] == "dev"]
        for name, data in ((CV_SET, own), (TRAIN_SET, tr), (DEV_SET, dv)):
            with open(packed / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for it in data:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
            meta = {"name": name, "clips": len(data), "hours": round(sum(i["n"] for i in data) / SR / 3600, 4),
                    "sample_rate": SR, "dtype": "int16 little-endian", "text_normalization": "tn-v1 (+CV apostrophe pre-step)",
                    "script": "scripts/d6_cv_pack.py", "index_only": name != CV_SET, "resampler": how,
                    "proposal": "docs/D6_CV_MANIFEST_PROPOSAL.md"}
            (packed / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        plan["sha256_after"] = {p.name: sha(p) for p in read_only}
        assert plan["sha256_after"] == plan["sha256_before"], "read-only source changed!"
    (PROP / ("pack_done.json" if a.execute else "pack_plan.json")).write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
