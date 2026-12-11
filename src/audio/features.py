"""Audio decoding and causal log-Mel feature extraction (spec sections 5 and 7.1).

Policy (preprocessing version "pp-v1"):
  * decode -> float32 in [-1, 1]
  * multichannel -> mono by averaging channels
  * resample to 16 kHz with soxr (band-limited, high quality) if needed; never by dropping samples
  * log-Mel: 25 ms Hann window, 10 ms hop, n_fft 512, HTK mel scale 20 Hz - 8 kHz,
    log(power + 1e-6). Frames are NOT centered: frame t covers samples
    [t*hop, t*hop + win), so features depend only on past/current audio (streamable).
"""
import io

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

PREPROCESSING_VERSION = "pp-v1"
SAMPLE_RATE = 16000


def decode_audio(data: bytes, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != target_sr:
        import soxr  # high-quality band-limited resampler
        wav = soxr.resample(wav, sr, target_sr, quality="HQ").astype(np.float32)
    return wav


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(n_mels: int, n_fft: int, sr: int, fmin: float = 20.0, fmax: float = None):
    fmax = fmax or sr / 2
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


class LogMel(nn.Module):
    def __init__(self, n_mels: int = 80, sample_rate: int = SAMPLE_RATE,
                 win_ms: float = 25.0, hop_ms: float = 10.0, n_fft: int = 512):
        super().__init__()
        self.n_mels = n_mels
        self.win = int(round(sample_rate * win_ms / 1000))
        self.hop = int(round(sample_rate * hop_ms / 1000))
        self.n_fft = n_fft
        assert n_fft >= self.win
        self.register_buffer("window", torch.hann_window(self.win, periodic=True), persistent=False)
        self.register_buffer("fb", torch.from_numpy(mel_filterbank(n_mels, n_fft, sample_rate)),
                             persistent=False)

    def num_frames(self, n_samples: int) -> int:
        return 0 if n_samples < self.win else (n_samples - self.win) // self.hop + 1

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, N) float32 -> (B, T, n_mels)."""
        if wav.size(-1) < self.win:
            return wav.new_zeros(wav.size(0), 0, self.n_mels)
        frames = wav.unfold(-1, self.win, self.hop) * self.window
        power = torch.fft.rfft(frames, n=self.n_fft).abs().pow(2)
        return torch.log(power @ self.fb.T + 1e-6)
