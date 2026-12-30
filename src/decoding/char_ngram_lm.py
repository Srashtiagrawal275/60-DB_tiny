"""Character (= tokenizer codepoint) n-gram language model with interpolated Kneser-Ney smoothing, for shallow fusion
in RNN-T beam search (V5 step 1, 2026-12-18).

Units are the model's own token ids (codepoint tokenizer, vocab 101), so every LM step lines up with a decoder step.
Storage is numpy only: an n-gram of k ids (each < 128) is packed into one int64 (7 bits per id), so counting is a
sort (np.unique) and lookup is a binary search. Two extra ids: BOS = 127 (left padding), EOS = 126.

    lm = CharNgramLM.build(list_of_id_lists, order=7, prune_from=6)   # counts n-grams once
    lm.save(path) / CharNgramLM.load(path)
    lm.logprobs(history_ids) -> np.float32 (V,) log P(next | last order-1 ids) over the model vocab, plus .eos(history)
"""
from collections import OrderedDict

import numpy as np

BOS, EOS, BITS = 127, 126, 7


def _pack(ctx):
    k = 0
    for t in ctx:
        k = (k << BITS) | int(t)
    return k


class CharNgramLM:
    def __init__(self, order, vocab, tables, discounts, cache_size=200_000):
        self.order, self.V = order, vocab
        self.t = tables          # per order k (1..N): dict keys (sorted int64), cnt (int32)
        self.D = discounts       # per order k: discount
        self._cache = OrderedDict()
        self.cache_size = cache_size

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, sents, order=7, vocab=101, prune_from=6, min_count_pruned=2, log=print):
        """sents: iterable of token-id lists (no blank). Highest order uses raw counts, lower orders continuation
        counts (number of distinct left contexts), as in interpolated Kneser-Ney."""
        seqs = []
        for s in sents:
            seqs.append(np.array([BOS] * (order - 1) + list(s) + [EOS], dtype=np.int64))
        tables, discounts = {}, {}
        uniq_next = None  # unique (k+1)-grams of the previous (higher) order, for continuation counts
        for k in range(order, 0, -1):
            if k == order:
                parts = []
                for a in seqs:
                    if len(a) < k:
                        continue
                    key = np.zeros(len(a) - k + 1, dtype=np.int64)
                    for j in range(k):
                        key = (key << BITS) | a[j:len(a) - k + 1 + j]
                    parts.append(key)
                allk = np.concatenate(parts)
                keys, cnt = np.unique(allk, return_counts=True)
                del allk, parts
            else:
                # continuation count of k-gram w_2..w_{k+1} = number of distinct w_1 with (w_1..w_{k+1}) seen
                suffix = uniq_next & ((1 << (BITS * k)) - 1)
                keys, cnt = np.unique(suffix, return_counts=True)
                del suffix
            uniq_next = keys
            n1, n2 = int((cnt == 1).sum()), int((cnt == 2).sum())
            discounts[k] = min(0.95, max(0.1, n1 / max(n1 + 2 * n2, 1)))
            if k >= prune_from:
                m = cnt >= min_count_pruned
                keys, cnt = keys[m], cnt[m]
            tables[k] = {"keys": keys, "cnt": cnt.astype(np.int32)}
            log(f"order {k}: {len(keys):,} n-grams kept, D={discounts[k]:.3f}")
        return cls(order, vocab, tables, discounts)

    def save(self, path):
        arr = {"order": np.array(self.order), "vocab": np.array(self.V)}
        for k, t in self.tables_items():
            arr[f"k{k}"], arr[f"c{k}"], arr[f"d{k}"] = t["keys"], t["cnt"], np.array(self.D[k])
        np.savez_compressed(path, **arr)

    def tables_items(self):
        return sorted(self.t.items())

    @classmethod
    def load(cls, path):
        z = np.load(path)
        order = int(z["order"])
        tables = {k: {"keys": z[f"k{k}"], "cnt": z[f"c{k}"]} for k in range(1, order + 1)}
        return cls(order, int(z["vocab"]), tables, {k: float(z[f"d{k}"]) for k in range(1, order + 1)})

    # ------------------------------------------------------------------ query
    def _slice(self, k, ctx):
        """next-token counts after context ctx (k-1 ids) in the order-k table -> (next ids, counts)."""
        t = self.t[k]
        base = _pack(ctx) << BITS if k > 1 else 0
        lo, hi = np.searchsorted(t["keys"], [base, base + (1 << BITS)])
        return (t["keys"][lo:hi] & ((1 << BITS) - 1)).astype(np.int64), t["cnt"][lo:hi]

    def _probs(self, ctx):
        """P(. | ctx) over 128 ids, interpolated KN, ctx = last order-1 ids (BOS-padded)."""
        p = None
        for k in range(1, self.order + 1):
            c = ctx[len(ctx) - (k - 1):] if k > 1 else ()
            w, n = self._slice(k, c)
            if k == 1:
                tot = float(n.sum())
                D = self.D[1]
                p = np.full(128, D * len(n) / tot / self.V)
                p[w] += np.maximum(n - D, 0) / tot
                continue
            tot = float(n.sum())
            if tot == 0:
                continue  # unseen context: keep lower-order distribution
            D = self.D[k]
            q = (D * len(n) / tot) * p
            q[w] += np.maximum(n - D, 0) / tot
            p = q
        return p

    def logprobs(self, hist):
        ctx = tuple(([BOS] * (self.order - 1) + list(hist))[-(self.order - 1):])
        v = self._cache.get(ctx)
        if v is None:
            p = self._probs(ctx)
            v = np.log(np.maximum(p, 1e-12)).astype(np.float32)
            self._cache[ctx] = v
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return v

    def eos(self, hist):
        return float(self.logprobs(hist)[EOS])

    def sentence_logprob(self, ids):
        h, s = [], 0.0
        for t in list(ids) + [EOS]:
            s += float(self.logprobs(h)[t]); h.append(t)
        return s
