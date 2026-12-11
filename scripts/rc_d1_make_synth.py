"""D1 (root-cause plan, 2026-12-08; PREPARED, run only after owner approval): synthetic acoustic-to-symbol data.

Hypothesis tested by D1: "the unchanged model + front-end + tokenizer + CTC + training recipe can learn a GENERALIZING
mapping from spectral content to symbols." Real speech is not needed for that question.

Alphabet: 20 symbols = the letters a..t (ids already in tokenizers/cp_test4_v1.json). Symbol k is a two-tone chord
(f1 from 5 low frequencies x f2 from 4 high frequencies) -> symbols differ ONLY in spectral shape:
  * every symbol has the same RMS (energy carries no information)
  * duration 60-160 ms (random), 10 ms raised-cosine ramps, +-3 % random frequency jitter per token
  * gaps 0-80 ms between symbols (>= 40 ms when the same symbol repeats, so a repeat is audible)
  * white noise at 25 dB SNR, random overall gain +-6 dB
Sequences: 4-25 symbols, no spaces. Train 3,000 sequences (seed 1), validation 300 (seed 3; used by training for
validation / best-checkpoint / early stopping), test 300 (seed 2; NEVER read by training - scored afterwards only by
scripts/rc_d1_analyze.py). Owner-approved revision 2026-12-08 (Fix 1).
Writes (new files only, existing data untouched):
  D:/STT-60db-data/packed/rc_d1_synth_train.{pcm,jsonl,meta.json}, rc_d1_synth_val.{...}, rc_d1_synth_test.{...}
Usage: python scripts/rc_d1_make_synth.py
"""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
LETTERS = "abcdefghijklmnopqrst"
F1 = [300, 450, 600, 800, 1000]
F2 = [1200, 1600, 2000, 2600]
FREQ = {c: (F1[k // 4], F2[k % 4]) for k, c in enumerate(LETTERS)}


def tone(c, rng):
    dur = rng.uniform(0.06, 0.16)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f1, f2 = (f * rng.uniform(0.97, 1.03) for f in FREQ[c])
    x = np.sin(2 * np.pi * f1 * t + rng.uniform(0, 6.28)) + np.sin(2 * np.pi * f2 * t + rng.uniform(0, 6.28))
    r = int(0.01 * SR)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, r))
    x[:r] *= ramp
    x[-r:] *= ramp[::-1]
    return x / np.sqrt(np.mean(x ** 2)) * 0.1          # equal RMS for every symbol


def sequence(rng):
    L = int(rng.integers(4, 26))
    text = "".join(rng.choice(list(LETTERS)) for _ in range(L))
    parts = [np.zeros(int(rng.uniform(0.05, 0.2) * SR))]
    for k, c in enumerate(text):
        parts.append(tone(c, rng))
        if k + 1 < L:
            g = rng.uniform(0.04, 0.08) if text[k + 1] == c else rng.uniform(0.0, 0.08)
            parts.append(np.zeros(int(g * SR)))
    parts.append(np.zeros(int(rng.uniform(0.05, 0.2) * SR)))
    x = np.concatenate(parts)
    sig_rms = 0.1
    x = x + rng.standard_normal(len(x)) * sig_rms / 10 ** (25 / 20)
    x *= 10 ** (rng.uniform(-6, 6) / 20)
    return text, np.clip(x, -1, 1)


def write(name, n, seed, packed):
    rng = np.random.default_rng(seed)
    off = 0
    with open(packed / f"{name}.pcm", "wb") as fp, open(packed / f"{name}.jsonl", "w", encoding="utf-8") as fj:
        for i in range(n):
            text, x = sequence(rng)
            pcm = (x * 32767).astype("<i2")
            fp.write(pcm.tobytes())
            fj.write(json.dumps({"id": f"synth:{name}:{i}", "language": "synth", "source": "rc_d1_synth",
                                 "group": f"synth:{seed}", "raw_text": text, "text": text,
                                 "offset": off, "n": len(pcm)}) + "\n")
            off += len(pcm)
    meta = {"name": name, "from": "scripts/rc_d1_make_synth.py", "clips": n, "hours": round(off / SR / 3600, 4),
            "sample_rate": SR, "dtype": "int16 little-endian", "seed": seed, "alphabet": FREQ}
    (packed / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(name, meta["clips"], "clips", meta["hours"], "h")


def main():
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    sets = (("rc_d1_synth_train", 3000, 1), ("rc_d1_synth_val", 300, 3), ("rc_d1_synth_test", 300, 2))
    for name, _, _ in sets:
        for ext in (".jsonl", ".pcm", ".meta.json"):
            assert not (packed / f"{name}{ext}").exists(), f"{name}{ext} exists; refusing to overwrite"
    for name, n, seed in sets:
        write(name, n, seed, packed)


if __name__ == "__main__":
    main()
