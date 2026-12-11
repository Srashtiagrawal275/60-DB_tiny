"""Error-rate metrics with no third-party dependency (spec section 11).

CER and WER are corpus-level: total edit operations / total reference units, the same
definition jiwer uses. Inputs are expected to be normalized already (normalize_for_asr).
Characters are Unicode code points, so a Devanagari vowel sign counts as one character.
"""


def edit_distance(ref, hyp) -> int:
    """Levenshtein distance between two sequences (substitution, insertion, deletion = 1)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def _rate(refs, hyps, split):
    if isinstance(refs, str):
        refs, hyps = [refs], [hyps]
    errors = total = 0
    for r, h in zip(refs, hyps, strict=True):
        ru, hu = split(r), split(h)
        errors += edit_distance(ru, hu)
        total += len(ru)
    return errors / max(total, 1)


def cer(refs, hyps) -> float:
    return _rate(refs, hyps, lambda s: list(s.strip()))  # outer spaces ignored, as in jiwer


def wer(refs, hyps) -> float:
    return _rate(refs, hyps, str.split)
