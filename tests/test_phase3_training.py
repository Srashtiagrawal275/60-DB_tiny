"""Phase 3 tests for metrics, packed data, batching, LR schedule and SpecAugment."""
import json

import numpy as np
import torch

from src.data.packed import PackedAudio, bucket_batches, collate, duration_batches, feature_lengths
from src.evaluation.metrics import cer, edit_distance, wer
from src.text.tokenizer import Tokenizer
from src.training.train import lr_at, spec_augment, speed_perturb


def test_edit_distance_and_rates():
    assert edit_distance("kitten", "sitting") == 3
    assert cer("abcd", "abcd") == 0.0
    assert cer("abcd", "abed") == 0.25
    assert wer("a b c d", "a x c") == 0.5          # 1 substitution + 1 deletion over 4 words
    assert cer(["नमस्ते"], ["नमस्त"]) == 1 / 6     # code points: न म स ् त े


def _packed(tmp_path, lens):
    pcm, off = [], 0
    with open(tmp_path / "t.jsonl", "w", encoding="utf-8") as f:
        for i, n in enumerate(lens):
            x = (np.arange(n) % 100 - 50).astype("<i2")
            pcm.append(x)
            f.write(json.dumps({"id": f"c{i}", "language": "hi" if i % 2 else "en", "text": "ab ba",
                                "offset": off, "n": n}) + "\n")
            off += n
    np.concatenate(pcm).tofile(tmp_path / "t.pcm")
    return PackedAudio(tmp_path, "t")


def test_packed_roundtrip(tmp_path):
    ds = _packed(tmp_path, [16000, 8000, 24000])
    assert len(ds) == 3 and ds.wav(1).shape == (8000,)
    assert np.allclose(ds.wav(2)[:3] * 32768, [-50, -49, -48])


def test_duration_batches_cover_all_and_respect_budget(tmp_path):
    lens = [int(16000 * s) for s in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1.5, 2.5)]
    ds = _packed(tmp_path, lens)
    for shuffle in (False, True):
        b = duration_batches(ds, 12.0, shuffle=shuffle, seed=3)
        flat = sorted(i for x in b for i in x)
        assert flat == list(range(len(ds)))
        for x in b:
            if len(x) > 1:
                assert max(ds.seconds(i) for i in x) * len(x) <= 12.0


def test_collate_shapes(tmp_path):
    ds = _packed(tmp_path, [16000, 8000])
    tok = Tokenizer.build(["ab ba"])
    wav, wl, tg, tl, items = collate(ds, [0, 1], tok)
    assert wav.shape == (2, 16000) and wl.tolist() == [16000, 8000]
    assert tl.tolist() == [5, 5] and tg.numel() == 10
    assert feature_lengths(wl).tolist() == [98, 48]


def test_lr_schedule():
    lrs = [lr_at(s, 1000, 1e-3, 100) for s in range(1000)]
    assert lrs[0] < lrs[50] < lrs[99] <= 1e-3 + 1e-12
    assert abs(lrs[100] - 1e-3) < 1e-6 and lrs[-1] < 1e-4


def test_spec_augment_training_only_copy():
    x = torch.randn(2, 100, 80)
    x0 = x.clone()
    y = spec_augment(x, torch.tensor([100, 60]), gen=torch.Generator().manual_seed(0))
    assert y.shape == x.shape and not torch.equal(x, y)
    assert torch.equal(x, x0)  # input untouched


def test_spec_augment_fill_is_cmvn_mean():
    """With fill = per-mel mean, every masked value equals the mean (0 after CMVN)."""
    x = torch.randn(1, 200, 80) + 5.0
    mean = torch.linspace(-3, 3, 80)
    y = spec_augment(x, torch.tensor([200]), n_freq=2, f_width=20, n_time=4, t_frac=0.1,
                     gen=torch.Generator().manual_seed(1), fill=mean)
    changed = y != x
    assert changed.any()
    assert torch.equal(y[changed], mean.expand_as(y)[changed])


def test_speed_perturb_lengths_and_identity():
    wav = torch.randn(2, 16000)
    lens = torch.tensor([16000, 8000])
    same, same_lens = speed_perturb(wav, lens, 1.0)
    assert same is wav and torch.equal(same_lens, lens)
    fast, fl = speed_perturb(wav, lens, 1.1)       # 10% faster -> ~1/1.1 as many samples
    slow, sl = speed_perturb(wav, lens, 0.9)
    assert abs(fast.size(1) - 16000 / 1.1) <= 2 and abs(slow.size(1) - 16000 / 0.9) <= 2
    assert fl.tolist() == [min(round(16000 / 1.1), fast.size(1)), round(8000 / 1.1)]
    assert sl.tolist() == [min(round(16000 / 0.9), slow.size(1)), round(8000 / 0.9)]
    # a 440 Hz tone becomes a 484 Hz tone at 1.1x
    t = torch.arange(16000) / 16000
    tone = torch.sin(2 * torch.pi * 440 * t)[None]
    f, _ = speed_perturb(tone, torch.tensor([16000]), 1.1)
    peak_hz = torch.fft.rfft(f[0]).abs().argmax().item() * 16000 / f.size(1)
    assert abs(peak_hz - 484) < 3


def test_bucket_batches_cover_all_budget_seeded(tmp_path):
    rng = np.random.default_rng(0)
    lens = [int(x) for x in rng.integers(8000, 160000, 300)]
    ds = _packed(tmp_path, lens)
    a = bucket_batches(ds, 60, bucket_clips=64, seed=7)
    flat = sorted(i for b in a for i in b)
    assert flat == list(range(len(lens)))                         # every clip exactly once
    assert all(len(b) == 1 or max(lens[i] for i in b) / 16000 * len(b) <= 60 for b in a)
    assert a == bucket_batches(ds, 60, bucket_clips=64, seed=7)  # reproducible (resume)
    b = bucket_batches(ds, 60, bucket_clips=64, seed=8)
    assert {frozenset(x) for x in a} != {frozenset(x) for x in b}  # new contents each epoch
    order = sorted(range(len(lens)), key=lambda i: lens[i])      # batches stay inside one length bucket
    bucket_of = {i: k // 64 for k, i in enumerate(order)}
    assert all(len({bucket_of[i] for i in x}) == 1 for x in a)


def test_index_only_packed_set(tmp_path):
    ds = _packed(tmp_path, [16000, 8000, 24000])
    with open(tmp_path / "idx.jsonl", "w", encoding="utf-8") as f:
        for it in reversed(ds.items):
            f.write(json.dumps(dict(it, pcm_set="t")) + "\n")
    ix = PackedAudio(tmp_path, "idx")
    assert ix.pcm is None and len(ix) == 3
    assert np.array_equal(ix.wav(0), ds.wav(2)) and np.array_equal(ix.wav(2), ds.wav(0))
