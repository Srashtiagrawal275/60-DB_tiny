"""Text normalization used for duplicate detection and (later) scoring.

Phase 2 only needs a conservative key for duplicate/leakage detection.
The training/scoring normalizer is finalized in Phase 3.
"""
import re
import unicodedata

_WS = re.compile(r"\s+")


def _strip_punct(t: str) -> str:
    # Remove Unicode punctuation (P*) and symbols (S*) except apostrophe.
    # Combining marks (M*: virama, matras, nukta) are kept, unlike a \w regex.
    return "".join(" " if (unicodedata.category(c)[0] in "PS" and c != "'") else c for c in t)
# Devanagari danda/double danda and common zero-width chars
_EXTRA = str.maketrans({"।": " ", "॥": " ", "‌": "", "‍": "", "﻿": ""})


def dedup_key(text: str) -> str:
    """Lower-cased, NFC, punctuation-free, whitespace-collapsed text."""
    t = unicodedata.normalize("NFC", text or "").translate(_EXTRA).lower()
    t = _strip_punct(t)
    return _WS.sub(" ", t).strip()


NORMALIZATION_VERSION = "tn-v1"


def normalize_for_asr(text: str) -> str:
    """Training/scoring target normalization, version tn-v1 (raw text is always kept separately).

    Rules: Unicode NFC; remove danda/double danda and ZWJ/ZWNJ/BOM; lowercase (Latin only,
    Indic scripts have no case); replace Unicode punctuation/symbols with space (apostrophe
    kept); collapse whitespace. Vowel signs, virama, nukta, anusvara, chandrabindu are kept.
    Digits are kept as written. NOTE: a shared number policy (digits vs words) is still
    open; People's Speech train spells numbers out while its test uses digits.
    """
    return dedup_key(text)


def script_of(ch: str) -> str:
    cp = ord(ch)
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isdigit():
        return "digit"
    if ch.isspace():
        return "space"
    if ch.isalpha():
        return "other_letter"
    return "symbol"
