"""Tokenizers (spec section 6): character units (Tokenizer) and SentencePiece subwords (SPTokenizer).

Token units:
  * "cluster" (default): a base character followed by all its combining marks
    (Unicode category M*: vowel signs/matras, virama, nukta, anusvara, chandrabindu) and
    ZWJ/ZWNJ. Combining marks are never separated from their base. Conjuncts
    (C + virama + C) remain a sequence of clusters, which keeps the vocabulary small.
  * "codepoint": one Unicode code point per token (for comparison experiments).

Index 0 is the CTC blank, 1 is <unk>. The space character is an ordinary token.
The vocabulary must be built from TRAINING transcripts only.
"""
import json
import unicodedata
from collections import Counter
from pathlib import Path

BLANK, UNK = "<blank>", "<unk>"
_JOINERS = {"‌", "‍"}


def split_units(text: str, mode: str = "cluster"):
    if mode == "codepoint":
        return list(text)
    units = []
    for ch in text:
        if units and units[-1] != " " and (unicodedata.category(ch).startswith("M") or ch in _JOINERS):
            units[-1] += ch
        else:
            units.append(ch)
    return units


ARTIFACT_FORMAT = "stt-tokenizer/1"


def _sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


class Tokenizer:
    def __init__(self, tokens, mode: str = "cluster"):
        self.mode = mode
        self.itos = [BLANK, UNK] + [t for t in tokens if t not in (BLANK, UNK)]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        # versioning metadata (set for tokenizers loaded from / saved as an artifact)
        self.name, self.version, self.parent, self.normalization = None, None, None, None

    # ---- versioned artifacts (append-only ids) ----------------------------------------------------
    def itos_sha256(self) -> str:
        return _sha256(json.dumps(self.itos, ensure_ascii=False).encode("utf-8"))

    def record(self) -> dict:
        """Everything needed to rebuild this tokenizer exactly (stored inside checkpoints)."""
        return {"format": ARTIFACT_FORMAT, "name": self.name, "version": self.version, "parent": self.parent,
                "normalization": self.normalization, "mode": self.mode, "itos": list(self.itos),
                "sha256_itos": self.itos_sha256()}

    def save_artifact(self, path, name, version=1, parent=None, normalization=None, note=None):
        self.name, self.version, self.parent, self.normalization = name, version, parent, normalization
        rec = self.record()
        if note:
            rec["note"] = note
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(rec, ensure_ascii=False, indent=0), encoding="utf-8")

    def extend(self, units):
        """New tokenizer version with `units` APPENDED; existing ids never change or move."""
        new = [u for u in dict.fromkeys(units) if u not in self.stoi]
        t = Tokenizer.__new__(Tokenizer)
        t.mode = self.mode
        t.itos = list(self.itos) + new
        t.stoi = {u: i for i, u in enumerate(t.itos)}
        t.name, t.normalization = self.name, self.normalization
        t.version = (self.version or 0) + 1
        t.parent = f"{self.name}@v{self.version}" if self.name else None
        return t

    @property
    def blank_id(self):
        return 0

    @property
    def unk_id(self):
        return 1

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, texts, mode: str = "cluster", min_count: int = 1):
        c = Counter()
        for t in texts:
            c.update(split_units(t, mode))
        tokens = sorted(u for u, n in c.items() if n >= min_count)
        return cls(tokens, mode)

    def encode(self, text: str):
        return [self.stoi.get(u, self.unk_id) for u in split_units(text, self.mode)]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i not in (self.blank_id,))

    def save(self, path):
        Path(path).write_text(json.dumps({"mode": self.mode, "itos": self.itos}, ensure_ascii=False,
                                         indent=0), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["mode"] == "spm":
            return SPTokenizer(Path(path).parent / d["model_file"])
        if d.get("format") == ARTIFACT_FORMAT:  # ids are taken verbatim, never re-sorted
            t = cls.__new__(cls)
            t.mode, t.itos = d["mode"], list(d["itos"])
            assert t.itos[:2] == [BLANK, UNK], "artifact must start with <blank>, <unk>"
            t.stoi = {u: i for i, u in enumerate(t.itos)}
            t.name, t.version, t.parent, t.normalization = (d.get("name"), d.get("version"), d.get("parent"),
                                                            d.get("normalization"))
            if "sha256_itos" in d:
                assert t.itos_sha256() == d["sha256_itos"], f"{path}: vocabulary does not match its hash"
            return t
        return cls(d["itos"][2:], d["mode"])


class SPTokenizer:
    """SentencePiece unigram subwords (mode "spm"), same interface as Tokenizer.

    Id 0 is the CTC/RNN-T blank (SentencePiece's pad piece, renamed <blank>), 1 is <unk>;
    no BOS/EOS. No extra normalization inside SentencePiece: text arrives already normalized
    (src/text/normalize.py), so the tokenizer must not change it. Built from TRAINING text only.
    `vocab_size` counts every id, blank and <unk> included."""

    mode = "spm"

    def __init__(self, model_file):
        import sentencepiece as spm
        self.model_file = Path(model_file)
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        assert self.sp.id_to_piece(0) == BLANK and self.sp.unk_id() == 1

    @property
    def blank_id(self):
        return 0

    @property
    def unk_id(self):
        return 1

    def __len__(self):
        return self.sp.get_piece_size()

    @classmethod
    def build(cls, texts, model_file, vocab_size=2048, seed_sentencepiece_size=1000000):
        import io
        import sentencepiece as spm
        model = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter([t for t in texts if t.strip()]), model_writer=model,
            model_type="unigram", vocab_size=vocab_size, character_coverage=1.0,
            split_by_whitespace=True, byte_fallback=False, normalization_rule_name="identity",
            remove_extra_whitespaces=False, pad_id=0, pad_piece=BLANK, unk_id=1, unk_piece=UNK,
            bos_id=-1, eos_id=-1, hard_vocab_limit=True, input_sentence_size=0,
            seed_sentencepiece_size=seed_sentencepiece_size, num_threads=8, minloglevel=2)
        Path(model_file).write_bytes(model.getvalue())
        return cls(model_file)

    def encode(self, text: str):
        return self.sp.encode(text)

    def decode(self, ids):
        return self.sp.decode([i for i in ids if i != self.blank_id])

    def record(self) -> dict:
        """The SentencePiece model itself (base64) + hash; stored inside checkpoints.
        SentencePiece ids cannot be extended append-only: a changed vocabulary is a new tokenizer."""
        import base64
        data = self.model_file.read_bytes()
        return {"format": ARTIFACT_FORMAT, "mode": "spm", "vocab_size": len(self),
                "model_b64": base64.b64encode(data).decode("ascii"), "sha256_model": _sha256(data)}

    def save(self, path):
        """Writes a small JSON pointer next to the .model file (Tokenizer.load reads it)."""
        model_file = Path(path).parent / self.model_file.name
        if model_file.resolve() != self.model_file.resolve():
            model_file.write_bytes(self.model_file.read_bytes())
        Path(path).write_text(json.dumps({"mode": "spm", "model_file": model_file.name}), encoding="utf-8")
