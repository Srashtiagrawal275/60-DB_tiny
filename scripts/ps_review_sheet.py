"""Review sheet for the 20 People's Speech samples (2026-12-09). Read-only on audio; writes new files only.

Keeps the existing sample ids (n = 1..20, ps_NN_snrXX.wav) from exports/ps_filtered_samples/index.tsv and adds
objective, signal-only aids for the owner's listening review (the decision itself is left EMPTY for the owner):
  lead_speech_s / trail_speech_s : time from clip start to first speech frame / from last speech frame to clip end
                                   (25 ms frames, speech = energy > noise floor + 10 dB)
  starts_mid_speech / ends_mid_speech : speech already present within the first / last 50 ms -> the cut is likely
                                   inside a word, so the first / last transcript word may be partial or missing
  longest_pause_s                : longest internal non-speech stretch
  text_note                      : text-only observation (reading the transcript, NOT listening) where relevant
Outputs: exports/ps_filtered_samples/review.tsv and review.html (audio players + transcripts, same ids)
Usage: .venv310gpu/Scripts/python scripts/ps_review_sheet.py
"""
import csv
import html
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "exports/ps_filtered_samples"
TEXT_NOTES = {  # text-only observations; the owner's listening decides
    1: "Ends mid-word ('...and she's go'): check the last word.",
    3: "Starts with 'martini' then 'thank you mr chairman': 'martini' is probably the tail of a name (e.g. a speaker "
       "introduction) cut at the clip start, or a mis-heard word. Check the first words; also ends mid-word ('the nati').",
    4: "'over two thousand incidents die every year from sudden unexpected infant deaths': 'incidents' is very likely "
       "a transcription error for 'infants'. Also starts with 'states' (fragment). Likely CORRECT if audio is clean.",
    5: "Starts mid-sentence ('that currently moves by truck were diverted to rail...'): the subject ('if freight') "
       "seems cut. Check whether the first spoken words match 'that currently'. Ends mid-word ('investment').",
    8: "'hudson wisconsin queening wanted to enter the spaghetti eating contest': 'queening' is unusual - possibly "
       "'queen' + a name, or a mis-transcription. Ends with 'i wasn't in favor of it i' (cut).",
    9: "'brown back' may be a mis-transcribed name; 'favorit' cut at the end.",
    11: "Repeated 'you know you know' - fine if spoken; ends 'seriousl' (cut).",
    15: "'signal at the highway and we'll look at how also possibly i believe that and the highway' reads garbled - "
        "check for mismatch.",
    20: "Starts with 'on it's the nature of our business to to really know quickly how things are changing' and ends "
        "'our primary clients are evidence that we do decline': the last phrase reads oddly (possibly mis-transcribed "
        "or two speakers). Check carefully.",
}


def edges(x, sr=16000):
    x = x.astype(np.float32) / 32768.0
    F, H = 400, 160
    n = 1 + max(0, (len(x) - F) // H)
    idx = np.arange(F)[None, :] + H * np.arange(n)[:, None]
    e = 10 * np.log10((x[np.minimum(idx, len(x) - 1)] ** 2).mean(1) + 1e-10)
    floor = np.percentile(e[e > -85] if (e > -85).sum() > 10 else e, 10)
    sp = e > floor + 10
    if not sp.any():
        return None
    first, last = int(np.argmax(sp)), int(n - 1 - np.argmax(sp[::-1]))
    lead, trail = first * H / sr, (len(x) - (last * H + F)) / sr
    gaps, run = [], 0
    for v in sp[first:last + 1]:
        run = run + 1 if not v else (gaps.append(run) or 0)
    return {"lead_speech_s": round(lead, 2), "trail_speech_s": round(max(trail, 0.0), 2),
            "starts_mid_speech": "yes" if lead < 0.05 else "no", "ends_mid_speech": "yes" if trail < 0.05 else "no",
            "longest_pause_s": round(max(gaps + [0]) * H / sr, 2)}


def main():
    out_t, out_h = EX / "review.tsv", EX / "review.html"
    for p in (out_t, out_h):
        assert not p.exists(), f"{p} exists; refusing to overwrite"
    rows = list(csv.DictReader(open(EX / "index.tsv", encoding="utf-8"), delimiter="\t"))
    cols = ["n", "clip_id", "audio_file", "series", "dur_s", "snr_db", "cps", "frames_per_label", "lead_speech_s",
            "trail_speech_s", "starts_mid_speech", "ends_mid_speech", "longest_pause_s", "focus", "text_note",
            "transcript", "decision (ACCEPT/REJECT/CORRECT)", "corrected_transcript", "reviewer_notes"]
    recs = []
    for r in rows:
        x, sr = sf.read(EX / r["audio_file"], dtype="int16")
        assert sr == 16000
        e = edges(x)
        n = int(r["n"])
        recs.append({**{k: r[k] for k in ("n", "clip_id", "audio_file", "series", "dur_s", "snr_db", "cps",
                                          "frames_per_label", "transcript")}, **e,
                     "focus": "YES" if n in (3, 4, 5, 8, 20) else "", "text_note": TEXT_NOTES.get(n, ""),
                     "decision (ACCEPT/REJECT/CORRECT)": "", "corrected_transcript": "", "reviewer_notes": ""})
    with open(out_t, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(recs)
    parts = ["<html><head><meta charset='utf-8'><title>People's Speech review (20 clips)</title><style>"
             "body{font-family:sans-serif;max-width:1100px;margin:auto}td,th{border:1px solid #ccc;padding:6px;"
             "vertical-align:top}table{border-collapse:collapse}.f{background:#fff4d6}</style></head><body>"
             "<h2>People's Speech candidate samples - listening review</h2><p>Mark each clip in review.tsv: "
             "ACCEPT (transcript matches), REJECT (serious mismatch / overlap / unusable), CORRECT (usable, transcript "
             "needs fixing; put the fix in corrected_transcript). Highlighted rows = focus clips (#3, #4, #5, #8, #20)."
             "</p><table><tr><th>#</th><th>audio</th><th>transcript</th><th>edges / notes</th></tr>"]
    for r in recs:
        parts.append(f"<tr class='{'f' if r['focus'] else ''}'><td>{r['n']}<br><small>{html.escape(r['clip_id'])}"
                     f"</small></td><td><audio controls preload='none' src='{r['audio_file']}'></audio><br>"
                     f"<small>{r['dur_s']} s, SNR {r['snr_db']} dB</small></td><td>{html.escape(r['transcript'])}</td>"
                     f"<td><small>starts mid-speech: {r['starts_mid_speech']} (lead {r['lead_speech_s']} s)<br>"
                     f"ends mid-speech: {r['ends_mid_speech']} (trail {r['trail_speech_s']} s)<br>"
                     f"longest pause: {r['longest_pause_s']} s<br>{html.escape(r['text_note'])}</small></td></tr>")
    parts.append("</table></body></html>")
    out_h.write_text("\n".join(parts), encoding="utf-8")
    for r in recs:
        print(r["n"], r["focus"] or "-", "start-mid:", r["starts_mid_speech"], r["lead_speech_s"], "end-mid:",
              r["ends_mid_speech"], r["trail_speech_s"], "pause", r["longest_pause_s"])


if __name__ == "__main__":
    main()
