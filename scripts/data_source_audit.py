"""Source-level data-quality audit (owner action plan 2026-12-08, section 5). Read-only.

Audits every clip of every source that is (or may be) used for training, straight from the packed audio:
  v1_clean_pool sources (Kathbath, Shrutilipi v1, NPTEL 3 h/course, MUCS), v1_hi_shrutilipi_v2, and ALL 131.9 h
  of IndicVoices in v1_train (with the v1_hi_iv_clean selection flagged).
Per clip: duration, digital silence, active-speech share, SNR estimate (scripts/iv_quality_score.score),
  clipped-sample share, leading/trailing silence, audio sha1, transcript stats, normalization changes,
  CTC feasibility for preset h_v1_4x (4x subsampling; frames needed = tokens + adjacent repeats).
Output: data/audit/clip_audit.jsonl (per clip) and data/audit/source_audit.json (per-source summary).
Usage: OMP_NUM_THREADS=1 .venv310gpu/Scripts/python scripts/data_source_audit.py
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from iv_quality_score import score  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SR, HOP, WIN = 16000, 160, 400
TOK = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
UNK = TOK.itos.index("<unk>")
DEV = re.compile(r"[ऀ-ॿ]")
LAT = re.compile(r"[A-Za-z]")


def enc_frames(n):
    f = (n - WIN) // HOP + 1 if n >= WIN else 0
    for _ in range(2):  # h_v1_4x: sub_stages 2
        f = (f - 1) // 2 + 1 if f > 0 else 0
    return f


def edge_silence(x):
    """Seconds of leading / trailing audio more than 30 dB below the clip's loudest 25 ms frame."""
    x = x.astype(np.float32) / 32768.0
    if len(x) < WIN:
        return 0.0, 0.0
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    e = 10 * np.log10((x[idx] ** 2).mean(axis=1) + 1e-10)
    on = np.nonzero(e > e.max() - 30)[0]
    if not len(on):
        return n * HOP / SR, 0.0
    return on[0] * HOP / SR, (n - 1 - on[-1]) * HOP / SR


def main():
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    out_dir = ROOT / "data/audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    assert not (out_dir / "clip_audit.jsonl").exists(), "clip_audit.jsonl exists; refusing to overwrite"
    iv_kept = {json.loads(l)["id"] for l in open(d / "v1_hi_iv_clean.jsonl", encoding="utf-8")}
    jobs = []  # (item, pcm_set)
    for l in open(d / "v1_clean_pool.jsonl", encoding="utf-8"):
        it = json.loads(l)
        jobs.append((it, it["pcm_set"]))
    for l in open(d / "v1_hi_shrutilipi_v2.jsonl", encoding="utf-8"):
        jobs.append((json.loads(l), "v1_hi_shrutilipi_v2"))
    for l in open(d / "v1_train.jsonl", encoding="utf-8"):
        it = json.loads(l)
        if it["source"] == "hi_indicvoices":
            jobs.append((it, "v1_train"))
    pcms = {}
    with open(out_dir / "clip_audit.jsonl", "w", encoding="utf-8") as f:
        for k, (it, ps) in enumerate(jobs):
            if ps not in pcms:
                pcms[ps] = np.memmap(d / f"{ps}.pcm", dtype="<i2", mode="r")
            x = np.asarray(pcms[ps][it["offset"]: it["offset"] + it["n"]])
            snr, act, floor, dsil, _ = score(x)
            lead, trail = edge_silence(x)
            ids = TOK.encode(it["text"])
            reps = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
            need, have = len(ids) + reps, enc_frames(it["n"])
            raw = it.get("raw_text", it["text"])
            rec = {"id": it["id"], "source": it["source"], "language": it["language"], "group": it["group"],
                   "iv_kept": it["id"] in iv_kept if it["source"] == "hi_indicvoices" else None,
                   "dur": round(it["n"] / SR, 3), "all_zero": bool(not np.any(x)),
                   "clip_frac": round(float(np.mean(np.abs(x.astype(np.int32)) >= 32767)), 6),
                   "snr_db": round(snr, 2), "active_frac": round(act, 3), "dsil_frac": round(dsil, 3),
                   "lead_sil": round(lead, 2), "trail_sil": round(trail, 2),
                   "sha1": hashlib.sha1(x.tobytes()).hexdigest(),
                   "chars": len(it["text"]), "words": len(it["text"].split()), "tokens": len(ids),
                   "repeats": reps, "unk": ids.count(UNK), "frames": have, "ctc_need": need,
                   "ctc_ok": 0 < need <= have,
                   "norm_changed": raw != it["text"], "raw_chars": len(raw),
                   "raw_has_tag": bool(re.search(r"<[^>]*>|\[[^\]]*\]", raw)),
                   "dev_chars": len(DEV.findall(it["text"])), "lat_chars": len(LAT.findall(it["text"])),
                   "cps": round(len(it["text"].replace(" ", "")) / max(it["n"] / SR * act, 0.1), 2),
                   "text": it["text"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (k + 1) % 20000 == 0:
                print(k + 1, "of", len(jobs), flush=True)
    summarize(out_dir)


def pct(a, ps=(5, 25, 50, 75, 95)):
    return [round(float(np.percentile(a, p)), 2) for p in ps] if len(a) else []


def summarize(out_dir):
    rows = defaultdict(list)
    for l in open(out_dir / "clip_audit.jsonl", encoding="utf-8"):
        r = json.loads(l)
        key = r["source"] + ("" if r["iv_kept"] is None else ("|kept" if r["iv_kept"] else "|not_kept"))
        rows[key].append(r)
        if r["source"] == "hi_indicvoices":
            rows["hi_indicvoices|ALL"].append(r)
    all_sha = Counter(r["sha1"] for k, rs in rows.items() if not k.endswith("|ALL") for r in rs)
    all_txt = Counter(r["text"] for k, rs in rows.items() if not k.endswith("|ALL") for r in rs
                      if len(r["text"]) >= 25)
    summ = {}
    for key, rs in sorted(rows.items()):
        dur = np.array([r["dur"] for r in rs])
        h = dur.sum() / 3600
        w = lambda m: round(100 * float(sum(r["dur"] for r in rs if m(r))) / 3600 / h, 2)  # noqa: E731
        sha = Counter(r["sha1"] for r in rs)
        txt = Counter(r["text"] for r in rs if len(r["text"]) >= 25)
        frac = [r["dur"] - round(r["dur"]) for r in rs]
        summ[key] = {
            "clips": len(rs), "hours": round(h, 2), "languages": dict(Counter(r["language"] for r in rs)),
            "groups": len({r["group"] for r in rs}),
            "invalid_all_zero_pct": round(100 * np.mean([r["all_zero"] for r in rs]), 3),
            "silence_pct_of_audio": round(100 * float(np.sum([r["dur"] * (1 - r["active_frac"]) for r in rs]))
                                          / float(dur.sum()), 2),
            "lead_sil_s": pct([r["lead_sil"] for r in rs]), "trail_sil_s": pct([r["trail_sil"] for r in rs]),
            "clips_with_clipping_pct": round(100 * np.mean([r["clip_frac"] > 0.0005 for r in rs]), 2),
            "snr_db": pct([r["snr_db"] for r in rs]),
            "dup_audio_within_source": sum(v - 1 for v in sha.values() if v > 1),
            "dup_audio_cross_source": sum(1 for r in rs if all_sha[r["sha1"]] > sha[r["sha1"]]),
            "repeated_transcript_clips_within_source": sum(v for v in txt.values() if v > 1),
            "repeated_transcript_clips_cross_source": sum(1 for r in rs if len(r["text"]) >= 25
                                                          and all_txt[r["text"]] > txt[r["text"]]),
            "norm_changed_pct": round(100 * np.mean([r["norm_changed"] for r in rs]), 2),
            "raw_tag_pct": round(100 * np.mean([r["raw_has_tag"] for r in rs]), 2),
            "unk_token_pct": round(100 * sum(r["unk"] for r in rs) / max(1, sum(r["tokens"] for r in rs)), 4),
            "latin_char_share_pct": round(100 * sum(r["lat_chars"] for r in rs)
                                          / max(1, sum(r["lat_chars"] + r["dev_chars"] for r in rs)), 2),
            "duration_s": pct(dur), "chars": pct([r["chars"] for r in rs]), "words": pct([r["words"] for r in rs]),
            "cps_active": pct([r["cps"] for r in rs]),
            "cps_outlier_pct_lt4_or_gt25": w(lambda r: r["cps"] < 4 or r["cps"] > 25),
            "ctc_infeasible_pct": round(100 * np.mean([not r["ctc_ok"] for r in rs]), 3),
            "frames_per_needed_label": pct([r["frames"] / max(1, r["ctc_need"]) for r in rs], (1, 5, 50)),
            "dur_fraction_mode": Counter(round(x % 1, 2) for x in frac).most_common(3),
        }
    (out_dir / "source_audit.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summarize"]:
        summarize(ROOT / "data/audit")
    else:
        main()
