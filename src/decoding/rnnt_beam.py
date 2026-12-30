"""RNN-T modified beam search (one symbol per encoder frame, icefall `modified_beam_search`) with optional shallow
fusion of a CharNgramLM (V5 step 1, 2026-12-18). Batch size 1; the encoder output is computed once by the caller, so
several (beam, lm_weight, bonus) settings can be tried on the same audio.

score(hyp) = sum log P_rnnt(tokens, blanks | audio) + lm_weight * sum log P_lm(token | history) + bonus * n_tokens
             (+ lm_weight * log P_lm(EOS | history) at the end)
lm_weight = 0 gives plain beam search. Hypotheses that become identical are merged (log-add of their scores).
"""
import math

import numpy as np
import torch

BLANK = 0


@torch.no_grad()
def modified_beam_search(model, enc, beam=4, lm=None, lm_weight=0.0, bonus=0.0, eos=True):
    """enc: (T, D) encoder output of one clip (model.encode()[0][i, :len]). Returns the best token list."""
    ctx = model.context_size
    start = (-1,) * (ctx - 1) + (BLANK,)
    use_lm = lm is not None and lm_weight != 0.0
    hyps = {start: 0.0}  # token tuple (with start context) -> total score
    ep = model.joiner.encoder_proj(enc)
    cache = {}
    dev = enc.device
    for t in range(enc.size(0)):
        keys = list(hyps)
        need = [k for k in keys if k[-ctx:] not in cache]
        if need:
            c = torch.tensor([list(k[-ctx:]) for k in need], dtype=torch.long, device=dev)
            dp = model.joiner.decoder_proj(model.decoder(c, need_pad=False)[:, 0])
            for k, v in zip(need, dp):
                cache[k[-ctx:]] = v
        dproj = torch.stack([cache[k[-ctx:]] for k in keys])
        logp = model.joiner.output_linear(torch.tanh(ep[t][None] + dproj)).float().log_softmax(-1).cpu().numpy()
        tot = logp + np.array([hyps[k] for k in keys], dtype=np.float32)[:, None]
        if use_lm:
            lmv = np.stack([lm.logprobs(k[ctx:])[: logp.shape[1]] for k in keys])
            ext = lm_weight * lmv + bonus
            ext[:, BLANK] = 0.0
            tot = tot + ext
        elif bonus:
            tot[:, 1:] += bonus
        V = tot.shape[1]
        flat = tot.ravel()
        n = min(beam, flat.size)
        idx = np.argpartition(-flat, n - 1)[:n]
        new = {}
        for i in idx:
            h, tok = divmod(int(i), V)
            ys = keys[h] if tok == BLANK else keys[h] + (tok,)
            s = float(flat[i])
            if ys in new:
                a, b = new[ys], s
                m = max(a, b)
                new[ys] = m + math.log(math.exp(a - m) + math.exp(b - m))
            else:
                new[ys] = s
        hyps = new
    if use_lm and eos:
        best = max(hyps, key=lambda k: hyps[k] + lm_weight * lm.eos(k[ctx:]))
    else:
        best = max(hyps, key=hyps.get)
    return list(best[ctx:])
