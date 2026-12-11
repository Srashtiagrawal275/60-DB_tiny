"""Stress test (2026-12-11): channel_augment on CUDA over many random clip lengths (the gate run crashed in cuFFT)."""
import sys, time, torch
sys.path.insert(0, ".")
from src.training.train import channel_augment
g = torch.Generator().manual_seed(0); dev = "cuda"
t0 = time.time(); n = 0
for it in range(400):
    B = 24
    lens = torch.randint(16000, 320000, (B,), generator=g)
    wav = torch.zeros(B, int(lens.max()))
    for b in range(B):
        wav[b, :lens[b]] = 0.1 * torch.randn(int(lens[b]), generator=g)
    wav = wav.to(dev)
    y = channel_augment(wav, lens, {"p_reverb": 1.0, "p_eq": 1.0, "p_phone": 0.5, "p_noise": 1.0}, g)
    assert torch.isfinite(y).all()
    for b in range(B):
        assert y[b, lens[b]:].abs().max().item() == 0 if lens[b] < y.size(1) else True
    n += B
torch.cuda.synchronize()
print(f"STRESS PASS: {n} clips, 400 batches, {time.time()-t0:.0f}s, cufft plan cache size {torch.backends.cuda.cufft_plan_cache.size}")
