"""NISP Hindi clip <-> transcript alignment check (2026-12-14, owner: "yes start"). READ-ONLY on NISP; writes only
experiments/nisp_hi_align/ (refuses to overwrite). No packing, no training.

Problem: NISP English transcripts carry item ids (`item0000 <text>`), Hindi transcripts do not. The prompt XMLs
(meta/.../hindi_images_xml, 60 speakers) show the recording order: common sentence(s) C_*, then the speaker's unique
sentences U_* (= blank-line-separated blocks of uniq/<spk>.txt), then paragraph lines P_*. The common-sentence texts
are missing (common_sents/ is empty, text exists only as JPG prompts).

Method: speech-only duration (frames within 30 dB of the clip's peak, 20 ms) must grow with transcript length. For each
speaker and each offset 0..4 (clip index of U_000), correlate active duration with characters over the U sentences;
choose the best offset. Speaker accepted if corr >= 0.90 (NISP English, whose mapping is known, gives 0.96 pooled and
>= 0.97 per speaker). Clip accepted if its chars-per-active-second is within 0.65x..1.5x of the speaker's median.
Paragraph clips are tested the same way (offset after the U block); used only if they pass the same thresholds.
Reference: the same statistic on NISP English (known mapping) is reported for comparison.
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
B = Path("C:/STT-60db-data-c/raw/nisp")
T = B / "meta/Hindi_master/scripts"
OUT = ROOT / "experiments" / "nisp_hi_align"
SPK_MIN_CORR = 0.90
CLIP_RATIO = (0.65, 1.5)


def blocks(p):
    out, cur = [], []
    for l in open(p, encoding="utf-8", errors="replace").read().split("\n"):
        if l.strip():
            cur.append(l.strip())
        elif cur:
            out.append(" ".join(cur)); cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def lines(p):
    return [l.strip() for l in open(p, encoding="utf-8", errors="replace") if l.strip()]


def clen(s):
    return len(re.sub(r"[^\w]", "", s))


def active(path):
    x, sr = sf.read(path, dtype="float32")
    fr = sr // 50
    m = len(x) // fr
    e = 10 * np.log10((x[:m * fr].reshape(m, fr) ** 2).mean(1) + 1e-12)
    return float((e > e.max() - 30).sum() / 50), len(x) / sr


def corr(a, c):
    return float(np.corrcoef(a, c)[0, 1]) if len(a) > 3 and np.std(a) > 0 and np.std(c) > 0 else -1.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    rows = [l.rstrip("\n").split("\t") for l in open(B / "files.tsv", encoding="utf-8")][1:]
    gender = {r[1][:8]: r[1].split("_")[3] for r in rows if r[0] == "Hindi_master/Hindi"}
    clips = collections.defaultdict(dict)
    for r in rows:
        if r[0] == "Hindi_master/Hindi":
            clips[r[1][:8]][int(r[1][-8:-4])] = r[1]
    split = {}
    for s in ("train", "test"):
        for line in open(B / "meta" / f"{s}_spkrID", encoding="utf-8"):
            if line.strip():
                p = line.strip().split("_")
                split[p[0] + "_" + p[1]] = s
    per_spk, out_rows = [], []
    for spk in sorted(clips):
        st = f"{spk}_Hin_{gender[spk]}"
        info = {"speaker": spk, "clips": len(clips[spk]), "nisp_split": split.get(spk, "unknown")}
        up, pp = T / "Hindi_txt/uniq" / f"{st}.txt", T / "Hindi_txt/para" / f"{st}.txt"
        if not up.exists():
            info["status"] = "no_transcript_file"; per_spk.append(info); continue
        U = blocks(up)
        P = lines(pp) if pp.exists() else []
        act = {i: active(B / "wav16k/Hindi" / f) for i, f in clips[spk].items()}
        best = max(range(5), key=lambda o: corr([act[i + o][0] for i in range(len(U)) if i + o in act],
                                                 [clen(U[i]) for i in range(len(U)) if i + o in act]))
        cu = corr([act[i + best][0] for i in range(len(U)) if i + best in act],
                  [clen(U[i]) for i in range(len(U)) if i + best in act])
        po = best + len(U)
        cp = corr([act[i + po][0] for i in range(len(P)) if i + po in act],
                  [clen(P[i]) for i in range(len(P)) if i + po in act])
        info.update({"n_uniq": len(U), "n_para": len(P), "offset": best, "corr_uniq": round(cu, 3),
                     "corr_para": round(cp, 3)})
        cand = [("uniq", i + best, U[i]) for i in range(len(U)) if i + best in act]
        if cp >= SPK_MIN_CORR:
            cand += [("para", i + po, P[i]) for i in range(len(P)) if i + po in act]
        if cu < SPK_MIN_CORR:
            info["status"] = "speaker_rejected_low_corr"; per_spk.append(info); continue
        ratios = [clen(t) / max(act[i][0], 0.1) for _, i, t in cand]
        med = float(np.median(ratios))
        acc = 0
        for (part, i, t), rr in zip(cand, ratios):
            ok = CLIP_RATIO[0] * med <= rr <= CLIP_RATIO[1] * med
            acc += ok
            out_rows.append({"id": f"nisp_hi:{clips[spk][i]}", "speaker": spk, "gender": gender[spk], "part": part,
                             "utt": i, "wav": str(B / "wav16k/Hindi" / clips[spk][i]), "raw_text": t,
                             "dur": round(act[i][1], 3), "active_s": round(act[i][0], 3),
                             "chars_per_active_s": round(rr, 2), "speaker_median_cps": round(med, 2),
                             "accepted": bool(ok), "nisp_split": info["nisp_split"]})
        info.update({"status": "accepted", "clips_accepted": acc, "clips_candidate": len(cand)})
        per_spk.append(info)
    acc = [r for r in out_rows if r["accepted"]]
    st = collections.Counter(s["status"] for s in per_spk)
    summary = {
        "speakers_total": len(per_spk), "speaker_status": dict(st),
        "offset_counts": dict(collections.Counter(s.get("offset") for s in per_spk if s.get("status") == "accepted")),
        "speakers_para_usable": sum(1 for s in per_spk if s.get("corr_para", -1) >= SPK_MIN_CORR),
        "accepted_clips": len(acc), "accepted_hours": round(sum(r["dur"] for r in acc) / 3600, 2),
        "accepted_hours_by_split": {s: round(sum(r["dur"] for r in acc if r["nisp_split"] == s) / 3600, 2)
                                    for s in ("train", "test", "unknown")},
        "accepted_speakers": len({r["speaker"] for r in acc}),
        "accepted_by_part_hours": {p: round(sum(r["dur"] for r in acc if r["part"] == p) / 3600, 2)
                                   for p in ("uniq", "para")},
        "rejected_clip_ratio_outliers": sum(1 for r in out_rows if not r["accepted"]),
        "pooled_corr_accepted": round(corr([r["active_s"] for r in acc],
                                           [clen(r["raw_text"]) for r in acc]), 3),
        "nisp_hindi_total_hours_on_disk": round(sum(float(r[4]) for r in rows if r[0] == "Hindi_master/Hindi") / 3600, 2),
        "thresholds": {"speaker_min_corr": SPK_MIN_CORR, "clip_cps_ratio_to_speaker_median": CLIP_RATIO},
    }
    (OUT / "per_speaker.json").write_text(json.dumps(per_spk, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / "clips.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for s in per_spk:
        if s.get("status") != "accepted":
            print("  not accepted:", s)


if __name__ == "__main__":
    main()
