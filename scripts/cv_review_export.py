"""Common Voice 27.0 English (India accent) - 20-sample export + review sheet (owner-approved 2026-12-09, option 3).

NO new download, NO filter change, NO D6 manifest, NO training. Reads the 1,018 already-selected clips in
D:/STT-60db-data/raw/en_cv27_india (selected.tsv) read-only.

For every selected clip it computes REPORT-ONLY scores (nothing is dropped), with the same code as the
People's Speech review (scripts/ps_quality_filter.py, scripts/ps_review_sheet.py):
  snr_db, active_frac, dsil_frac (iv_quality_score.score), clip_frac, cps, fpl (CTC frames per needed label),
  unk (tokenizer cp_test4_v1 <unk> count after tn-v1 normalisation), digits,
  lead/trail speech, starts/ends_mid_speech, longest_pause (ps_review_sheet.edges)
20 samples: one clip per speaker (seeded), spread evenly over the SNR range, like the People's Speech export.
Outputs (new files only; refuses to overwrite):
  data/cv27_india_quality.jsonl                  scores for all 1,018 clips
  exports/cv27_india_samples/cv_NN_snrXX.wav     16 kHz PCM16 mono
  exports/cv27_india_samples/{review.tsv, review.html, summary.json}
Usage: .venv310gpu/Scripts/python scripts/cv_review_export.py
"""
import csv
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from iv_quality_score import score  # noqa: E402
from ps_quality_filter import frames, SNR_MIN, CPS, ACT_MIN, DSIL_MAX, CLIP_MAX, FPL_MIN  # noqa: E402
from ps_review_sheet import edges  # noqa: E402
from src.text.normalize import normalize_for_asr  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

SR, SEED = 16000, 20261209
SRC = Path("D:/STT-60db-data/raw/en_cv27_india")
csv.field_size_limit(1 << 30)


def load16(p):
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16), sr


def ps_rule_flags(q):  # People's Speech rule, REPORT ONLY (owner: filters are not to be modified)
    r = []
    if q["snr_db"] < SNR_MIN: r.append("snr<35")
    if not CPS[0] <= q["cps"] <= CPS[1]: r.append("cps")
    if q["active_frac"] < ACT_MIN: r.append("active<0.5")
    if q["dsil_frac"] > DSIL_MAX: r.append("digital_silence")
    if q["clip_frac"] > CLIP_MAX: r.append("clipping")
    if q["fpl"] < FPL_MIN: r.append("ctc_tight")
    if q["unk"]: r.append("unk")
    return r


def main():
    out_q, ex = ROOT / "data/cv27_india_quality.jsonl", ROOT / "exports/cv27_india_samples"
    for p in (out_q, ex):
        assert not p.exists(), f"{p} exists; refusing to overwrite"
    tok = Tokenizer.load(ROOT / "tokenizers/cp_test4_v1.json")
    rows = list(csv.DictReader(open(SRC / "selected.tsv", encoding="utf-8"), delimiter="\t",
                               quoting=csv.QUOTE_NONE, escapechar="\\"))
    assert len(rows) == 1018, len(rows)
    Q = []
    with open(out_q, "w", encoding="utf-8") as fq:
        for r in rows:
            x, sr0 = load16(SRC / "clips" / r["path"])
            snr, act, floor, dsil, _ = score(x)
            text = normalize_for_asr(r["sentence"])
            ids = tok.encode(text)
            need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
            dur = len(x) / SR
            q = {"path": r["path"], "client_id": r["client_id"], "gender": r["gender"], "age": r["age"],
                 "src_sr": sr0, "dur": round(dur, 3), "dur_meta_ms": int(r["duration_ms"]),
                 "snr_db": round(snr, 2), "active_frac": round(act, 3), "dsil_frac": round(dsil, 3),
                 "clip_frac": round(float((np.abs(x.astype(np.int32)) >= 32735).mean()), 5),
                 "cps": round(len(text.replace(" ", "")) / max(dur * act, 0.1), 2),
                 "fpl": round(frames(len(x)) / max(need, 1), 3), "unk": ids.count(1),
                 "digits": any(c.isdigit() for c in text), "sentence": r["sentence"], "text": text,
                 **(edges(x) or {"lead_speech_s": None, "trail_speech_s": None, "starts_mid_speech": "no_speech",
                                 "ends_mid_speech": "no_speech", "longest_pause_s": None})}
            q["ps_rule_flags"] = ps_rule_flags(q)
            Q.append(q)
            fq.write(json.dumps(q, ensure_ascii=False) + "\n")
    # 20 samples: one per speaker, spread over the SNR range
    rng = random.Random(SEED)
    by_spk = {}
    for q in Q:
        by_spk.setdefault(q["client_id"], []).append(q)
    spk = sorted(by_spk); rng.shuffle(spk)
    cand = sorted((rng.choice(sorted(by_spk[s], key=lambda q: q["path"])) for s in spk), key=lambda q: q["snr_db"])
    pick = [cand[int(k * (len(cand) - 1) / 19)] for k in range(20)]
    ex.mkdir(parents=True)
    cols = ["n", "clip_id", "audio_file", "speaker", "gender", "age", "dur_s", "snr_db", "cps", "frames_per_label",
            "lead_speech_s", "trail_speech_s", "starts_mid_speech", "ends_mid_speech", "longest_pause_s",
            "ps_rule_flags", "transcript_original", "transcript_normalised",
            "decision (ACCEPT/REJECT/CORRECT)", "corrected_transcript", "reviewer_notes"]
    recs = []
    for n, q in enumerate(pick, 1):
        x, _ = load16(SRC / "clips" / q["path"])
        fn = f"cv_{n:02d}_snr{int(q['snr_db'])}.wav"
        sf.write(ex / fn, x, SR, subtype="PCM_16")
        recs.append({"n": n, "clip_id": q["path"], "audio_file": fn, "speaker": q["client_id"][:12],
                     "gender": q["gender"], "age": q["age"], "dur_s": q["dur"], "snr_db": q["snr_db"],
                     "cps": q["cps"], "frames_per_label": q["fpl"], "lead_speech_s": q["lead_speech_s"],
                     "trail_speech_s": q["trail_speech_s"], "starts_mid_speech": q["starts_mid_speech"],
                     "ends_mid_speech": q["ends_mid_speech"], "longest_pause_s": q["longest_pause_s"],
                     "ps_rule_flags": ",".join(q["ps_rule_flags"]), "transcript_original": q["sentence"],
                     "transcript_normalised": q["text"], "decision (ACCEPT/REJECT/CORRECT)": "",
                     "corrected_transcript": "", "reviewer_notes": ""})
    with open(ex / "review.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t"); w.writeheader(); w.writerows(recs)
    parts = ["<html><head><meta charset='utf-8'><title>Common Voice India-accent review (20 clips)</title><style>"
             "body{font-family:sans-serif;max-width:1100px;margin:auto}td,th{border:1px solid #ccc;padding:6px;"
             "vertical-align:top}table{border-collapse:collapse}</style></head><body>"
             "<h2>Common Voice 27.0 English, India and South Asia accent - listening review</h2><p>For each clip check: "
             "understandable? begins and ends cleanly (no cut word)? transcript matches? Mark in review.tsv: ACCEPT / "
             "REJECT / CORRECT (put the fix in corrected_transcript). Same rules as exports/ps_filtered_samples/"
             "REVIEW_RULES.md.</p><table><tr><th>#</th><th>audio</th><th>transcript</th><th>signal aids</th></tr>"]
    for r in recs:
        parts.append(f"<tr><td>{r['n']}<br><small>{html.escape(r['clip_id'])}<br>{r['gender']}, {r['age']}</small>"
                     f"</td><td><audio controls preload='none' src='{r['audio_file']}'></audio><br><small>{r['dur_s']}"
                     f" s, SNR {r['snr_db']} dB</small></td><td>{html.escape(r['transcript_original'])}</td><td><small>"
                     f"starts mid-speech: {r['starts_mid_speech']} (lead {r['lead_speech_s']} s)<br>ends mid-speech: "
                     f"{r['ends_mid_speech']} (trail {r['trail_speech_s']} s)<br>longest pause: {r['longest_pause_s']}"
                     f" s<br>PS-rule flags (info only): {html.escape(r['ps_rule_flags'] or 'none')}</small></td></tr>")
    parts.append("</table></body></html>")
    (ex / "review.html").write_text("\n".join(parts), encoding="utf-8")

    def pct(f): return round(100 * sum(map(f, Q)) / len(Q), 1)
    med = lambda k: float(np.median([q[k] for q in Q if q[k] is not None]))
    summ = {"clips": len(Q), "hours": round(sum(q["dur"] for q in Q) / 3600, 4), "speakers": len(by_spk),
            "src_sample_rates": dict(Counter(q["src_sr"] for q in Q)),
            "median": {k: med(k) for k in ("snr_db", "cps", "fpl", "lead_speech_s", "trail_speech_s", "active_frac")},
            "pct_starts_mid_speech": pct(lambda q: q["starts_mid_speech"] == "yes"),
            "pct_ends_mid_speech": pct(lambda q: q["ends_mid_speech"] == "yes"),
            "pct_no_speech_detected": pct(lambda q: q["starts_mid_speech"] == "no_speech"),
            "pct_unk": pct(lambda q: q["unk"] > 0), "pct_digits": pct(lambda q: q["digits"]),
            "pct_pass_ps_rule_info_only": pct(lambda q: not q["ps_rule_flags"]),
            "ps_rule_flag_counts_info_only": dict(Counter(f for q in Q for f in q["ps_rule_flags"]).most_common()),
            "samples": [{"n": r["n"], "clip": r["clip_id"], "snr": r["snr_db"]} for r in recs]}
    (ex / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
