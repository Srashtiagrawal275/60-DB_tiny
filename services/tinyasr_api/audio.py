"""Audio decoding, resampling to 16 kHz mono float32, and Silero voice activity detection."""
import gzip
import io

import numpy as np
import soundfile
import soxr

RATE = 16000
ENCODINGS = {"pcm_s16le": 2, "pcm_f32le": 4, "mulaw": 1, "alaw": 1}


class BadAudio(ValueError):
    pass


def _g711_tables():
    code = np.arange(256)
    u = ~code & 0xFF
    magnitude = ((((u & 0x0F) << 3) + 0x84) << ((u >> 4) & 7)) - 0x84
    mulaw = np.where(u & 0x80, -magnitude, magnitude)
    a = code ^ 0x55
    exponent, mantissa = (a >> 4) & 7, (a & 0x0F) << 4
    magnitude = np.where(exponent == 0, mantissa + 8, (mantissa + 0x108) << np.maximum(exponent - 1, 0))
    alaw = np.where(a & 0x80, magnitude, -magnitude)
    return {"mulaw": (mulaw / 32768).astype(np.float32), "alaw": (alaw / 32768).astype(np.float32)}


G711 = _g711_tables()


def decode_file(data):
    try:
        samples, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (soundfile.LibsndfileError, RuntimeError) as error:
        raise BadAudio(f"could not read the audio (use WAV, FLAC, OGG or MP3): {error}") from None
    mono = samples.mean(axis=1)
    if rate != RATE:
        mono = soxr.resample(mono, rate, RATE)
    return clean(mono)


def clean(samples):
    return np.clip(np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0).astype(np.float32)


def raise_quiet(samples):
    """Very quiet files lose words, so bring their peak up. Normal files are left exactly as they are."""
    peak = float(np.abs(samples).max(initial=0))
    return samples * (0.9 / peak) if 0.0005 < peak < 0.1 else samples


def uncovered(segments, words, shortest=1.0):
    """Stretches of speech, at least `shortest` seconds long, in which no word was written."""
    gaps = []
    for s in segments:
        start = s["start"]
        for w in [w for w in words if w["end"] > s["start"] and w["start"] < s["end"]]:
            gaps.append((start, w["start"]))
            start = max(start, w["end"])
        gaps.append((start, s["end"]))
    return [(a, b) for a, b in gaps if b - a >= shortest]


class StreamDecoder:
    """Raw packets of any size -> 16 kHz mono; keeps split samples and resampler state between packets."""

    def __init__(self, encoding, rate):
        self.encoding, self.width, self.rest = encoding, ENCODINGS[encoding], b""
        self.resampler = None if rate == RATE else soxr.ResampleStream(rate, RATE, 1, dtype="float32")

    def push(self, data, last=False):
        data = self.rest + data
        cut = len(data) - len(data) % self.width
        data, self.rest = data[:cut], data[cut:]
        if self.encoding == "pcm_s16le":
            samples = np.frombuffer(data, "<i2").astype(np.float32) / 32768
        elif self.encoding == "pcm_f32le":
            samples = np.frombuffer(data, "<f4").astype(np.float32)
        else:
            samples = G711[self.encoding][np.frombuffer(data, np.uint8)]
        samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
        if self.resampler:
            samples = self.resampler.resample_chunk(samples, last=last)
        return clean(samples)


class VadModel:
    def __init__(self, path):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            gzip.decompress(path.read_bytes()), options, providers=["CPUExecutionProvider"])


class Vad:
    """32 ms frames. Speech starts above 0.5 and ends after `silence_ms` at or below 0.35."""

    FRAME, CONTEXT = 512, 64
    VOICED_LIMIT = 30 * RATE // FRAME

    def __init__(self, model, silence_ms=320):
        self.session = model.session
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(self.CONTEXT, np.float32)
        self.rest = np.zeros(0, np.float32)
        self.position = self.quiet = 0
        self.need = silence_ms * RATE // 1000
        self.speaking = False
        self.voiced = []  # speech frames, for language detection

    def push(self, samples):
        events = []
        samples = np.concatenate([self.rest, samples])
        whole = len(samples) - len(samples) % self.FRAME
        self.rest = samples[whole:]
        for start in range(0, whole, self.FRAME):
            x = np.concatenate([self.context, samples[start:start + self.FRAME]])
            self.context = x[-self.CONTEXT:]
            p, self.state = self.session.run(
                None, {"input": x[None], "state": self.state, "sr": np.array(RATE, np.int64)})
            p = float(p[0, 0])
            begin, self.position = self.position, self.position + self.FRAME
            if p > 0.35 and len(self.voiced) < self.VOICED_LIMIT:
                self.voiced.append(x[self.CONTEXT:])
            if not self.speaking:
                if p > 0.5:
                    self.speaking, self.quiet = True, 0
                    events.append({"type": "speech_start", "at": round(begin / RATE, 3)})
            elif p > 0.35:
                self.quiet = 0
            else:
                self.quiet += self.FRAME
                if self.quiet >= self.need:
                    self.speaking = False
                    events.append({"type": "speech_end", "at": round((self.position - self.quiet) / RATE, 3)})
        return events

    def speech(self):
        return np.concatenate(self.voiced) if self.voiced else np.zeros(0, np.float32)

    def finish(self):
        if not self.speaking:
            return []
        self.speaking = False
        return [{"type": "speech_end", "at": round((self.position + len(self.rest)) / RATE, 3)}]


def first_speech(model, samples):
    """Up to 30 s of speech, reading no further than needed."""
    vad = Vad(model)
    for start in range(0, len(samples), 10 * RATE):
        vad.push(samples[start:start + 10 * RATE])
        if len(vad.voiced) >= Vad.VOICED_LIMIT:
            break
    return vad.speech()


def speech_segments(model, samples):
    vad = Vad(model)
    events = vad.push(samples) + vad.finish()
    return [{"start": a["at"], "end": b["at"]} for a, b in zip(events[::2], events[1::2])]
