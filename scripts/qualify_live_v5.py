"""Replay existing clips through the microphone adapter. No device is opened."""
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(sys.prefix) / "live_deps"))
from src.streaming.live_v5 import (ROOT, CK, TOK, Session, Inbox, load, replay,
                                   sha, torch, np, sf, psutil, stats)
from types import SimpleNamespace

D = ROOT / "reports/model2_v5_live_microphone_qualification"


def suite(device, rows, data):
    proc = psutil.Process()
    start = time.perf_counter()
    m, tok = load(device)
    if device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    results = []
    for r in rows:
        raw = data[r["id"]].astype(np.float32) / 32768
        # Repeat samples only for a 48k transport fixture. Reference scores use native audio.
        for rate in (16000, 48000):
            import io
            wav = io.BytesIO()
            x = raw[:, None] if rate == 16000 else np.repeat(np.repeat(raw, 3), 2).reshape(-1, 2)
            inbox = Inbox(rate, x.shape[1])
            s = Session(m, tok, rate, x.shape[1])
            proc.cpu_percent()
            t = time.perf_counter()
            peak = proc.memory_info().rss
            with sf.SoundFile(wav, "w", rate, x.shape[1], format="WAV", subtype="FLOAT") as out:
                while s.count < len(x):
                    packet = x[s.count:s.count + (479 if s.count % 2 == 0 else 1031)]
                    inbox.callback(packet, len(packet), SimpleNamespace(inputBufferAdcTime=0), None)
                    offset, block = inbox.q.get_nowait()
                    out.write(block)
                    if s.feed(block, offset) is not None:
                        peak = max(peak, proc.memory_info().rss)
                end = time.perf_counter()
                s.finish()
                elapsed = time.perf_counter() - end
            duration = time.perf_counter()-t
            cpu = proc.cpu_percent()
            wav.seek(0)
            import tempfile
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "fixture.wav"
                path.write_bytes(wav.getvalue())
                p = replay(s, path)
            row = dict(lang=r["lang"], id=r["id"], rate=rate, seconds=len(x)/rate,
                       metrics=s.metrics(), parity=p, rss_bytes=peak, cpu_percent=cpu,
                       finish_s=elapsed, transport_rtf=duration*rate/len(x),
                       archive_original_equal=s.raw.digest()==__import__('hashlib').sha256(x.tobytes()).digest(),
                       archived_offline_equal=s.text()==r["offline"] if rate==16000 else None)
            results.append(row)
            print(device, rate, r["lang"], p["exact"], p["classification"], len(s.times), flush=True)
    return dict(load_seconds=load_s, parameter_count=m.num_params(), cases=results,
                gpu_peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = np.load(CK.parent / "dev_audio.npz")
    with (D.parent / "model2_v5_streaming_qualification/offline_streaming_comparison.csv").open(encoding="utf-8-sig") as f:
        panel = list(csv.DictReader(f))
    rows = [next(r for r in panel if r["lang"]==l and r["duration"]==d)
            for l in ("hi","hi-en","en") for d in ("short","medium","long")]
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        dest = D / (device + "_" + str(time.time_ns()) + ".json")
        result = suite(device, rows, data)
        with dest.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
