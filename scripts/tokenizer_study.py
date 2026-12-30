"""Tokenizer study for the architecture redesign (read-only on data; writes only to
experiments/arch_redesign/tokenizers/).

Trains SentencePiece unigram and BPE models at 1024 and 1536 ids on the TRAINING transcripts
of v3_gate_train only (the same text the model trains on; evaluation text is never used for
training a tokenizer). Then measures, on train and on each evaluation set:
  * unk rate (coverage), tokens per word (fragmentation) per language,
  * frames per token at 25 Hz (Zipformer2 output) and 4x/40 ms, and the share of clips where
    tokens > frames (CTC-infeasible) or frames/token < 2,
  * vocabulary composition (Devanagari / Latin / mixed / other pieces),
  * how often a word is split into single characters,
alongside the existing codepoint tokenizer (tokenizers/cp_test4_v1.json) as the baseline arm.
Refuses to overwrite existing outputs.
"""
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sentencepiece as spm  # noqa: E402

from src.text.tokenizer import Tokenizer  # noqa: E402

PACKED = Path("D:/STT-60db-data/packed")
OUT = ROOT / "experiments" / "arch_redesign" / "tokenizers"
TRAIN = "v3_gate_train"
EVALS = ["v3_eval_vaani", "v3_eval_nisp", "v1_val", "v1_test_svarah", "v1_cv27_hi_test", "v1_test_mucs"]
MAX_S, MIN_S = 20.0, 0.5   # same clip filter as configs/v3_gate.yaml


def load(name, filt=False):
    items = [json.loads(line) for line in open(PACKED / f"{name}.jsonl", encoding="utf-8")]
    if filt:
        items = [it for it in items if MIN_S <= it["n"] / 16000 <= MAX_S]
    return items


def script_of(piece):
    s = piece.replace("\u2581", "")
    dev = any("\u0900" <= c <= "\u097f" for c in s)
    lat = any("a" <= c.lower() <= "z" for c in s)
    if not s:
        return "space"
    return "mixed" if dev and lat else "deva" if dev else "latin" if lat else "other"


def frames(n_samples):
    f = (n_samples - 400) // 160 + 1 if n_samples >= 400 else 0       # 100 Hz log-Mel
    zf = max(0, ((f - 7) // 2 + 1) // 2)                               # Zipformer2 25 Hz
    c4 = f
    for _ in range(2):
        c4 = (c4 - 1) // 2 + 1 if c4 > 0 else 0                        # Conformer 4x (h_v2_4x)
    return zf, c4


def lang(it):
    return it.get("language", "?")


def measure(enc, unk_id, items):
    by = {}
    for it in items:
        L = lang(it)
        d = by.setdefault(L, {"tok": 0, "words": 0, "unk": 0, "fpt_zf": [], "fpt_c4": [], "infeas": 0,
                              "lt2": 0, "n": 0, "charsplit_words": 0})
        ids = enc(it["text"])
        zf, c4 = frames(it["n"])
        d["n"] += 1
        d["tok"] += len(ids)
        d["unk"] += sum(1 for i in ids if i == unk_id)
        words = it["text"].split()
        d["words"] += len(words)
        if ids:
            d["fpt_zf"].append(zf / len(ids))
            d["fpt_c4"].append(c4 / len(ids))
            d["infeas"] += int(len(ids) > zf)
            d["lt2"] += int(zf / len(ids) < 2)
        for w in words:
            if len(w) > 1 and len(enc(w)) >= len(w):
                d["charsplit_words"] += 1
    out = {}
    for L, d in sorted(by.items()):
        q = lambda xs, p: round(statistics.quantiles(xs, n=100)[p - 1], 3) if len(xs) > 1 else None  # noqa: E731
        out[L] = {"clips": d["n"], "tokens_per_word": round(d["tok"] / max(d["words"], 1), 3),
                  "unk_rate": round(d["unk"] / max(d["tok"], 1), 5),
                  "frames_per_token_25hz_median": q(d["fpt_zf"], 50), "frames_per_token_25hz_p1": q(d["fpt_zf"], 1),
                  "frames_per_token_c4_median": q(d["fpt_c4"], 50),
                  "infeasible_share_25hz": round(d["infeas"] / d["n"], 4),
                  "fpt_lt2_share_25hz": round(d["lt2"] / d["n"], 4),
                  "words_split_to_chars_share": round(d["charsplit_words"] / max(d["words"], 1), 4)}
    return out


def train_spm(texts, model_type, vocab):
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts), model_writer=buf, model_type=model_type, vocab_size=vocab,
        character_coverage=1.0, split_by_whitespace=True, byte_fallback=False,
        normalization_rule_name="identity", remove_extra_whitespaces=False, pad_id=0, pad_piece="<blank>",
        unk_id=1, unk_piece="<unk>", bos_id=-1, eos_id=-1, hard_vocab_limit=True, input_sentence_size=0,
        num_threads=1, minloglevel=2)  # 1 thread + fixed seed: reproducible
    return buf.getvalue()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    if hasattr(spm, "set_random_generator_seed"):
        spm.set_random_generator_seed(20261214)
    train = load(TRAIN, filt=True)
    texts = [it["text"] for it in train if it["text"].strip()]
    th = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    evals = {e: load(e) for e in EVALS if (PACKED / f"{e}.jsonl").exists()}
    report = {"train_set": TRAIN, "train_clips": len(train), "train_text_sha256": th,
              "clip_filter_seconds": [MIN_S, MAX_S], "eval_sets": list(evals), "arms": {}}

    cp = Tokenizer.load(ROOT / "tokenizers" / "cp_test4_v1.json")
    arms = {"codepoint_cp_test4_v1": (cp.encode, cp.unk_id, len(cp), None)}
    for mt in ("unigram", "bpe"):
        for v in (1024, 1536):
            data = train_spm(texts, mt, v)
            name = f"spm_{mt}_{v}"
            (OUT / f"{name}.model").write_bytes(data)
            sp = spm.SentencePieceProcessor(model_proto=data)
            assert sp.id_to_piece(0) == "<blank>" and sp.unk_id() == 1
            comp = {}
            for i in range(2, sp.get_piece_size()):
                k = script_of(sp.id_to_piece(i))
                comp[k] = comp.get(k, 0) + 1
            arms[name] = (sp.encode, 1, sp.get_piece_size(), {"sha256_model": hashlib.sha256(data).hexdigest(),
                                                              "vocab_composition": comp})
    for name, (enc, unk, n, extra) in arms.items():
        rec = {"vocab_size": n, "train": measure(enc, unk, train)}
        rec.update({e: measure(enc, unk, its) for e, its in evals.items()})
        if extra:
            rec.update(extra)
        report["arms"][name] = rec
        t = rec["train"]
        print(name, n, {L: (v["tokens_per_word"], v["frames_per_token_25hz_median"], v["infeasible_share_25hz"])
                        for L, v in t.items()}, flush=True)
    (OUT / "tokenizer_study.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
