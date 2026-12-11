"""Fixed evaluation harness (spec section 11): the SAME scoring for every experiment.

Reports per language: clips, hours, CER, WER (on tn-v1 normalized text), plus
  * macro average: mean over languages (a small language counts as much as a large one);
  * micro average: pooled over all clips.
Greedy CTC or greedy RNN-T decoding. Hypotheses are returned so errors can be inspected.

Still to add (needs owner decisions / data): transliteration-tolerant Hinglish score and the
shared English number policy (People's Speech train spells numbers, test uses digits).
"""
from collections import defaultdict

import torch

from src.data.packed import collate, duration_batches, feature_lengths
from src.decoding.ctc import greedy_ids
from src.evaluation.diversity import diversity
from src.evaluation.metrics import cer, wer


@torch.no_grad()
def evaluate(model, featurizer, ds, tokenizer, device="cpu", max_batch_seconds=240.0, keep_hyps=True,
             decoder="ctc"):
    """decoder: "ctc" (greedy CTC, every model) or "rnnt" (greedy RNN-T, hybrid model only)."""
    model.eval()
    refs, hyps, langs, ids, tok_ids, secs = [], [], [], [], [], []
    for idx in duration_batches(ds, max_batch_seconds, shuffle=False):
        wav, wav_lens, _, _, items = collate(ds, idx, tokenizer)
        feats = featurizer(wav.to(device))
        fl = feature_lengths(wav_lens).to(device)
        if decoder == "rnnt":
            seqs = model.greedy_rnnt(feats, fl)
        else:
            logits, out_lens = model(feats, fl)
            seqs = greedy_ids(logits, out_lens, tokenizer.blank_id)  # same ids greedy_decode uses
        hyps += [tokenizer.decode(s) for s in seqs]
        tok_ids += [list(s) for s in seqs]
        refs += [it["text"] for it in items]
        langs += [it["language"] for it in items]
        ids += [it["id"] for it in items]
        secs += [round(it["n"] / 16000, 2) for it in items]
    by = defaultdict(lambda: ([], []))
    for r, h, lang in zip(refs, hyps, langs):
        by[lang][0].append(r)
        by[lang][1].append(h)
    hours = defaultdict(float)
    for it in ds.items:
        hours[it["language"]] += it["n"] / 16000 / 3600
    per_lang = {lang: {"clips": len(r), "hours": round(hours[lang], 3),
                       "cer": round(cer(r, h), 4), "wer": round(wer(r, h), 4)}
                for lang, (r, h) in sorted(by.items())}
    res = {"per_language": per_lang,
           "macro": {m: round(sum(v[m] for v in per_lang.values()) / max(len(per_lang), 1), 4)
                     for m in ("cer", "wer")},
           "micro": {"cer": round(cer(refs, hyps), 4), "wer": round(wer(refs, hyps), 4)},
           "clips": len(refs),
           "diversity": diversity(hyps, tok_ids, langs, tokenizer)}
    if keep_hyps:
        res["hyps"] = [{"id": i, "lang": lang, "ref": r, "hyp": h}
                       for i, lang, r, h in zip(ids, langs, refs, hyps)]
        res["hyps_detail"] = [{"id": i, "lang": lang, "sec": s, "ref": r, "hyp": h, "n_tokens": len(t),
                               "cer": round(cer(r, h), 4)}
                              for i, lang, s, r, h, t in zip(ids, langs, secs, refs, hyps, tok_ids)]
    return res
