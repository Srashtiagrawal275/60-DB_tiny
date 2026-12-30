"""Local V5 microphone adapter. No changes to the model or its streaming state."""
import hashlib
import json
import os
from pathlib import Path
import queue
import time
import uuid

import numpy as np
import psutil
import soundfile as sf
import soxr
import torch

from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.streaming.v5_r1 import V5Stream
from src.text.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt"
TOK = ROOT / "tokenizers/cp_test4_v1.json"
HASH = "bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a"
THASH = "31b9e2af4b8429e2aaa4bc59a144ac6c1c9064f2bf6b87e936877372aab338c7"
clock = time.perf_counter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(device="cpu"):
    if sha(CK) != HASH or sha(TOK) != THASH:
        raise ValueError("Unapproved checkpoint or tokenizer")
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    if (not meta["inference_only"] or meta["tokenizer_sha256"] != THASH
            or ck["tokenizer"] != json.loads(TOK.read_text(encoding="utf8"))):
        raise ValueError("Inference metadata mismatch")
    tok = Tokenizer.load(TOK)
    m = Zipformer2Transducer(meta["n_mels"], len(tok), **meta["preset"])
    m.load_state_dict(ck["model"], strict=True)
    if m.num_params() != 16256669 or len(tok) != 101:
        raise ValueError("Unexpected model dimensions")
    return m.eval().to(device), tok


def stats(values):
    if not len(values):
        return None
    return dict(n=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95)))


class Session:
    def __init__(self, model, tok, rate, channels):
        if not 8000 <= rate <= 192000 or not 1 <= channels <= 32:
            raise ValueError("Unsupported input format")
        self.stream = V5Stream(model)
        self.tok, self.rate, self.channels = tok, rate, channels
        self.rs = None if rate == 16000 else soxr.ResampleStream(rate, 16000, 1, quality="HQ")
        self.raw, self.pcm = hashlib.sha256(), hashlib.sha256()
        self.count = self.peak = 0
        self.infer = 0.
        self.times = []
        self.start = clock()

    def feed(self, x, offset, final=False):
        if self.stream.closed or offset != self.count:
            raise ValueError("Closed session or packet order error")
        if (x.ndim != 2 or x.shape[1] != self.channels or x.dtype != np.float32
                or len(x) > self.rate * 2 or not np.isfinite(x).all()):
            raise ValueError("Invalid input packet")
        if not len(x) and not final:
            return
        self.raw.update(x.tobytes())
        self.count += len(x)
        mono = x.mean(axis=1, dtype=np.float32)
        y = self.rs.resample_chunk(mono, last=final) if self.rs else mono
        self.pcm.update(y.tobytes())
        t = clock()
        ids = self.stream.push(torch.from_numpy(y), final=final)
        self.infer += clock() - t
        self.peak = max(self.peak, self.stream.buf.numel())
        if ids and not final:
            self.times.append(clock() - self.start)
            return self.text()

    def text(self):
        return self.tok.decode(self.stream.dec["hyps"][0])

    def finish(self):
        self.feed(np.empty((0, self.channels), np.float32), self.count, True)
        if not self.count or abs(self.stream.samples - self.count * 16000 / self.rate) > 1:
            raise ValueError("Empty capture or sample count mismatch")
        return self.text()

    def metrics(self):
        return dict(input_frames=self.count, expected_16k=self.count * 16000 / self.rate,
                    model_samples=self.stream.samples, peak_pending_samples=self.peak,
                    first_partial_s=self.times[0] if self.times else None,
                    update_interval_s=stats(np.diff(self.times)), partials=len(self.times),
                    inference_rtf=self.infer * self.rate / self.count)


@torch.inference_mode()
def replay(session, path):
    model, tok = session.stream.m, session.tok
    other = Session(model, tok, session.rate, session.channels)
    with sf.SoundFile(path) as f:
        if f.samplerate != session.rate or f.channels != session.channels:
            raise ValueError("Archive format mismatch")
        for block in f.blocks(blocksize=997, dtype="float32", always_2d=True):
            other.feed(block, other.count)
    stream_text = other.finish()
    result = dict(capture=session.text(), replay=stream_text, offline=None, exact=None,
                  raw_equal=session.raw.digest() == other.raw.digest(),
                  pcm_equal=session.pcm.digest() == other.pcm.digest(), classification=None)
    if not result["raw_equal"]:
        result["classification"] = "archive or capture"
    elif not result["pcm_equal"]:
        result["classification"] = "resampling"
    elif session.stream.dec["hyps"] != other.stream.dec["hyps"]:
        result["classification"] = "packetization or state"
    n = session.stream.samples
    device = session.stream.dev
    free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else psutil.virtual_memory().available
    # Offline attention can use quadratic memory. Never split the utterance to claim parity.
    if n < 1680 or 128 * (n // 320 + 1)**2 > free * .6:
        result["offline_skip"] = "too short or insufficient offline memory budget"
        return result
    raw = sf.read(path, dtype="float32", always_2d=True)[0].mean(axis=1)
    y = soxr.resample(raw, session.rate, 16000, quality="HQ") if session.rs else raw
    if hashlib.sha256(y.tobytes()).digest() != session.pcm.digest():
        result["classification"] = "offline resampling"
    feat = session.stream.front(torch.from_numpy(y)[None].to(device))
    ids = model.greedy_rnnt(feat, torch.tensor([feat.size(1)], device=device))[0]
    result.update(offline=tok.decode(ids), exact=tok.decode(ids) == stream_text == session.text(),
                  token_equal=ids == session.stream.dec["hyps"][0] == other.stream.dec["hyps"][0])
    if not result["token_equal"] and not result["classification"]:
        result["classification"] = "unresolved inference divergence"
    return result


class Inbox:
    def __init__(self, rate, channels):
        self.q = queue.Queue(maxsize=128)
        self.rate, self.channels = rate, channels
        self.frames = self.high = 0
        self.error = None
        self.latency = []

    def receive(self, x, frames, stamp, status):
        if status or frames != len(x) or frames > self.rate * 2 or x.shape != (frames, self.channels):
            raise ValueError(str(status) or "Invalid microphone buffer")
        if frames:
            self.q.put_nowait((self.frames, x.copy()))
            self.frames += frames
            self.high = max(self.high, self.q.qsize())
            if stamp.inputBufferAdcTime and stamp.currentTime >= stamp.inputBufferAdcTime:
                self.latency.append(stamp.currentTime - stamp.inputBufferAdcTime)

    def callback(self, *args):
        import sounddevice as sd
        try:
            self.receive(*args)
        except Exception as e:
            self.error = str(e) or "Microphone queue overflow"
            raise sd.CallbackAbort from e


def capture(model, tok, device, stop, notify, seconds=None, folder=None):
    import sounddevice as sd
    info = sd.query_devices(device, "input")
    rate = int(info["default_samplerate"])
    channels = min(2, info["max_input_channels"])
    inbox = Inbox(rate, channels)
    session = Session(model, tok, rate, channels)
    folder = folder or Path(os.getenv("LOCALAPPDATA", Path.home())) / "V5Private"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / (uuid.uuid4().hex + ".wav")
    proc = psutil.Process()
    proc.cpu_percent()
    resource = []
    with sd.InputStream(device=device, samplerate=rate, channels=channels, dtype="float32",
                        blocksize=0, callback=inbox.callback) as mic, sf.SoundFile(
                            path, "x", rate, channels, subtype="FLOAT") as out:
        session.start = last = tick = clock()
        notify("status", "Recording • " + info["name"])
        stopping = False
        while True:
            now = clock()
            if inbox.error:
                raise RuntimeError(inbox.error)
            if not stopping:
                if not mic.active or now - last > 3:
                    raise RuntimeError("Input interrupted. Reconnect and start a new session.")
                if stop.is_set() or (seconds and now - session.start >= seconds):
                    stopped = now
                    mic.stop()
                    stopping = True
                    notify("status", "Finalizing")
            if stopping and inbox.q.empty():
                break
            try:
                offset, block = inbox.q.get(timeout=.05)
            except queue.Empty:
                continue
            last = clock()
            out.write(block)
            text = session.feed(block, offset)
            if text is not None:
                notify("partial", text)
            if last - tick >= 1:
                resource.append([last-session.start, proc.cpu_percent(), proc.memory_info().rss])
                tick = last
        if session.count != inbox.frames or out.tell() != inbox.frames:
            raise RuntimeError("Capture accounting mismatch")
        final = session.finish()
        end = clock()
    notify("final", final)
    report = dict(session.metrics(), device=info["name"], rate=rate, channels=channels,
                  capture_latency_s=stats(inbox.latency), peak_queue=inbox.high,
                  stop_to_final_s=end-stopped, start_to_final_s=end-session.start,
                  resource_seconds_cpu_percent_rss_bytes=resource)
    path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    parity = replay(session, path)
    path.with_suffix(".parity.json").write_text(json.dumps(parity, ensure_ascii=False), encoding="utf8")
    return report, parity, path
