"""Output-diversity metrics (master prompt §11): detect constant-output collapse at every evaluation.

Pure functions of the decoded hypotheses; they never touch the model or any random state.
"""
from collections import Counter


def _stats(hyps, ids, tokenizer=None):
    n = len(hyps)
    if n == 0:
        return {"clips": 0}
    c = Counter(hyps)
    top, top_n = c.most_common(1)[0]
    tok = Counter(t for s in ids for t in s)
    top_tok = tok.most_common(1)[0][0] if tok else None
    return {
        "clips": n,
        "unique_transcripts": len(c),
        "unique_pct": round(100 * len(c) / n, 2),
        "most_frequent_transcript": top,
        "most_frequent_transcript_pct": round(100 * top_n / n, 2),   # % of clips with this identical output
        "most_frequent_token": (tokenizer.decode([top_tok]) if tokenizer is not None and top_tok is not None
                                else top_tok),
        "empty_pct": round(100 * sum(1 for s in ids if len(s) == 0) / n, 2),
        "one_token_pct": round(100 * sum(1 for s in ids if len(s) == 1) / n, 2),
        "mean_tokens": round(sum(len(s) for s in ids) / n, 2),
    }


def diversity(hyps, ids, langs, tokenizer=None):
    """hyps: decoded strings; ids: token-id lists (blank-free); langs: language per clip."""
    out = {"overall": _stats(hyps, ids, tokenizer), "per_language": {}}
    for lang in sorted(set(langs)):
        sel = [i for i, x in enumerate(langs) if x == lang]
        out["per_language"][lang] = _stats([hyps[i] for i in sel], [ids[i] for i in sel], tokenizer)
    return out
