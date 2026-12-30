"""V5 step 1 (2026-12-18): build the character n-gram language model for beam-search fusion.

Text = training transcripts only: unique texts of v4_full_w4 (current training list) + the role "train" clips of the
new Vaani selection (experiments/v5/vaani_select.jsonl). Excluded: any sentence that is also a reference in a test or
tuning set (v3_eval_vaani, v3_eval_nisp, v1_val, Vaani dev = role "dev"), so test scores stay honest.

    python scripts/v5_lm_build.py [order]     -> experiments/v5/lm/char{order}.npz + lm_meta.json + held-out perplexity
"""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.decoding.char_ngram_lm import CharNgramLM  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

PACKED = Path("D:/STT-60db-data/packed")
OUT = ROOT / "experiments" / "v5" / "lm"


def texts(path, role=None):
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if role is None or r.get("role") == role:
            yield r["text"]


def main():
    order = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.load(ROOT / "tokenizers" / "cp_test4_v1.json")
    banned = set()
    for n in ("v3_eval_vaani", "v3_eval_nisp", "v1_val"):
        banned |= set(texts(PACKED / f"{n}.jsonl"))
    sel = ROOT / "experiments" / "v5" / "vaani_select.jsonl"
    banned |= set(texts(sel, "dev"))
    corpus = set(texts(PACKED / "v4_full_w4.jsonl")) | set(texts(sel, "train"))
    n_all = len(corpus)
    corpus = sorted(corpus - banned)
    ids = [tok.encode(s) for s in corpus]
    ids = [x for x in ids if x and 1 not in x]   # drop sentences with unknown tokens
    rng = random.Random(1)
    held = set(rng.sample(range(len(ids)), 2000))
    train = [x for i, x in enumerate(ids) if i not in held]
    t0 = time.time()
    lm = CharNgramLM.build(train, order=order, prune_from=order)
    p = OUT / f"char{order}.npz"
    lm.save(p)
    # held-out per-character perplexity (sentences not used to build this LM)
    s = n = 0
    for i in sorted(held):
        s += lm.sentence_logprob(ids[i]); n += len(ids[i]) + 1
    meta = {"order": order, "sentences_total": n_all, "excluded_test_or_dev_sentences": n_all - len(corpus),
            "sentences_used": len(train), "chars_used": sum(len(x) for x in train),
            "heldout_char_perplexity": round(math.exp(-s / n), 3), "build_seconds": round(time.time() - t0),
            "file": str(p), "file_mb": round(p.stat().st_size / 1e6, 1),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (OUT / f"char{order}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
