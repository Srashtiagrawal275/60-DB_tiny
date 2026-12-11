"""Phase 1 teacher-access probe for the 60db STT REST API (POST /stt).

Sends a small list of audio files once each, under a hard audio-duration budget,
and saves the raw responses together with provenance. The API key is read from
SIXTYDB_API_KEY (env var or the project .env file) and is never printed or saved.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API_URL = "https://api.60db.ai/stt"
MIME = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg",
        ".m4a": "audio/mp4", ".webm": "audio/webm", ".mp4": "video/mp4"}
PROJECT = Path(__file__).resolve().parents[1]

# Settings chosen so the output reflects the raw acoustic model:
# no LLM refinement, no keyword boosting, no script correction, no caching.
FORM = {
    "language": "auto",
    "return_timestamps": "word",
    "include_confidence": "true",
    "diarize": "false",
    "script_correction": "false",
    "cache": "false",
}


def load_key() -> str:
    key = os.environ.get("SIXTYDB_API_KEY", "")
    env = PROJECT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("SIXTYDB_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        sys.exit("SIXTYDB_API_KEY not set")
    return key


def duration_sec(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--budget-sec", type=float, default=300.0)
    ap.add_argument("--out", type=Path, default=PROJECT / "experiments" / "phase1_api_check")
    args = ap.parse_args()

    durations = {f: duration_sec(f) for f in args.files}
    total = sum(durations.values())
    ledger_path = args.out / "budget_ledger.json"
    prior = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {"calls": []}
    already = sum(c["sec"] for c in prior["calls"])  # counts every attempt, even rejected ones
    print(f"Already used: {already:.1f}s | planned: {total:.1f}s | budget: {args.budget_sec:.0f}s")
    if already + total > args.budget_sec:
        sys.exit("Refusing: cumulative audio would exceed budget")

    key = load_key()
    args.out.mkdir(parents=True, exist_ok=True)
    ledger = prior["calls"]
    for f, dur in durations.items():
        t0 = time.time()
        with open(f, "rb") as fh:
            r = requests.post(API_URL, headers={"Authorization": f"Bearer {key}"},
                              data=FORM, files={"file": (f.name, fh, MIME.get(f.suffix.lower(), "application/octet-stream"))},
                              timeout=180)
        wall = time.time() - t0
        try:
            body = r.json()
        except ValueError:
            body = {"raw_text": r.text[:2000]}
        record = {
            "source_file": str(f), "source_duration_sec": round(dur, 3),
            "request": {"url": API_URL, "form": FORM},
            "http_status": r.status_code, "wall_time_sec": round(wall, 2),
            "rate_limit_headers": {k: v for k, v in r.headers.items() if k.lower().startswith("x-ratelimit")},
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "label_type": "machine_generated_teacher_hypothesis",
            "response": body,
        }
        (args.out / f"rest_{f.stem}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        ledger.append({"file": f.name, "sec": round(dur, 2), "status": r.status_code,
                       "timestamp_utc": record["timestamp_utc"]})
        ledger_path.write_text(json.dumps(
            {"budget_sec": args.budget_sec, "audio_sent_sec": round(sum(c["sec"] for c in ledger), 2),
             "calls": ledger}, indent=2), encoding="utf-8")
        print(f"{f.name}: HTTP {r.status_code}, {dur:.1f}s audio, {wall:.1f}s wall")

    print(f"Cumulative audio sent (all runs): {sum(c['sec'] for c in ledger):.1f}s / {args.budget_sec:.0f}s")


if __name__ == "__main__":
    main()
