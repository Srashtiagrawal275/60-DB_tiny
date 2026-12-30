"""Packed-audio dataset and length-bucketed batching (reads scripts/phase3_pack_audio.py output).

Audio stays on disk (numpy.memmap), so memory use is independent of dataset size.
Batches are built by total audio duration rather than clip count, from clips of similar
length, which keeps padding (wasted compute) small and memory use predictable.
"""
import json
import random
from pathlib import Path

import numpy as np
import torch

SR = 16000


class PackedAudio:
    def __init__(self, packed_dir, name, max_seconds=None, min_seconds=0.0):
        d = Path(packed_dir)
        self.items = [json.loads(line) for line in open(d / f"{name}.jsonl", encoding="utf-8")]
        if max_seconds or min_seconds:
            self.items = [it for it in self.items
                          if it["n"] >= min_seconds * SR and (not max_seconds or it["n"] <= max_seconds * SR)]
        # Index-only set (2026-12-08): no <name>.pcm of its own; each item names the packed set holding its
        # audio ("pcm_set") and its offset there, so large training pools need no copied audio.
        self._dir = d
        self._pcms = {}
        self.pcm = np.memmap(d / f"{name}.pcm", dtype="<i2", mode="r") if (d / f"{name}.pcm").exists() else None

    def __len__(self):
        return len(self.items)

    def wav(self, i) -> np.ndarray:
        it = self.items[i]
        pcm = self.pcm
        if "pcm_set" in it:
            pcm = self._pcms.get(it["pcm_set"])
            if pcm is None:
                pcm = self._pcms[it["pcm_set"]] = np.memmap(self._dir / f"{it['pcm_set']}.pcm", dtype="<i2", mode="r")
        return pcm[it["offset"]: it["offset"] + it["n"]].astype(np.float32) / 32768.0

    def seconds(self, i) -> float:
        return self.items[i]["n"] / SR

    def hours(self) -> float:
        return sum(it["n"] for it in self.items) / SR / 3600


def duration_batches(ds: PackedAudio, max_batch_seconds: float, shuffle: bool, seed: int = 0,
                     bucket_size: int = 64):
    """List of index lists. Sort by length, cut into batches whose padded size
    (max length x count) stays under max_batch_seconds; shuffle batch order if requested."""
    order = sorted(range(len(ds)), key=lambda i: ds.items[i]["n"])
    if shuffle:  # local shuffle within small windows of similar length, for variety across epochs
        rng = random.Random(seed)
        for s in range(0, len(order), bucket_size):
            win = order[s:s + bucket_size]
            rng.shuffle(win)
            order[s:s + bucket_size] = sorted(win, key=lambda i: ds.items[i]["n"])
    batches, cur, cur_max = [], [], 0.0
    for i in order:
        sec = ds.seconds(i)
        if cur and max(cur_max, sec) * (len(cur) + 1) > max_batch_seconds:
            batches.append(cur)
            cur, cur_max = [], 0.0
        cur.append(i)
        cur_max = max(cur_max, sec)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed + 1).shuffle(batches)
    return batches


def bucket_batches(ds: PackedAudio, max_batch_seconds: float, bucket_clips: int, seed: int):
    """Shuffled length-bucket sampler (E5, 2026-12-08; opt-in via config `sampler: bucket`).

    Sort clips by length and cut the order into buckets of `bucket_clips` consecutive clips. Shuffle INSIDE each
    bucket (no re-sort, so clips of all sources that share a length range are mixed), cut batches within the
    bucket with the same padded-size rule as duration_batches, then shuffle the order of all batches.
    One seed per epoch -> new bucket contents and batch order every epoch, reproducible on resume.
    Why: with ~150k clips, duration_batches packs runs of near-identical lengths, and each source has its own
    length pattern (MUCS: 99 % of clips are whole seconds + 0.55 s), so 89 % of its batches were >= 90 % one
    language (E2's 9.5 h set: 30 %). bucket_clips=2048 on v1_clean_pool: 22 % such batches, 1.5 % padding."""
    rng = random.Random(seed)
    order = sorted(range(len(ds)), key=lambda i: ds.items[i]["n"])
    batches = []
    for s in range(0, len(order), bucket_clips):
        bucket = order[s:s + bucket_clips]
        rng.shuffle(bucket)
        cur, cur_max = [], 0.0
        for i in bucket:
            sec = ds.seconds(i)
            if cur and max(cur_max, sec) * (len(cur) + 1) > max_batch_seconds:
                batches.append(cur)
                cur, cur_max = [], 0.0
            cur.append(i)
            cur_max = max(cur_max, sec)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(ds: PackedAudio, idx, tokenizer):
    """-> wav (B, N) float32 zero-padded, wav_lens (B,), targets (sum L,), target_lens (B,), items."""
    wavs = [torch.from_numpy(ds.wav(i)) for i in idx]
    wav_lens = torch.tensor([len(w) for w in wavs])
    wav = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    tg = [torch.tensor(tokenizer.encode(ds.items[i]["text"]), dtype=torch.long) for i in idx]
    return wav, wav_lens, torch.cat(tg), torch.tensor([len(t) for t in tg]), [ds.items[i] for i in idx]


def feature_lengths(wav_lens, win=400, hop=160):
    return torch.where(wav_lens >= win, torch.div(wav_lens - win, hop, rounding_mode="floor") + 1,
                       torch.zeros_like(wav_lens))


def estimate_cmvn(ds: PackedAudio, featurizer, max_clips=500, seed=0):
    """Global per-mel mean/std from a seeded sample of TRAINING clips."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(ds)), min(max_clips, len(ds)))
    s = s2 = None
    n = 0
    with torch.no_grad():
        for i in idx:
            f = featurizer(torch.from_numpy(ds.wav(i))[None])[0].double()
            s = f.sum(0) if s is None else s + f.sum(0)
            s2 = (f * f).sum(0) if s2 is None else s2 + (f * f).sum(0)
            n += f.size(0)
    mean = s / n
    std = (s2 / n - mean * mean).clamp_min(1e-10).sqrt()
    return mean.float(), std.float()

