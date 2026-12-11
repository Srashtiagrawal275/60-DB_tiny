"""CTC decoding (spec section 7.3)."""
import torch


def greedy_ids(logits: torch.Tensor, lengths: torch.Tensor, blank: int = 0):
    """logits (B,T,V) -> list of token-id lists: argmax, collapse repeats, drop blanks."""
    best = logits.argmax(-1).cpu()
    out = []
    for b in range(best.size(0)):
        prev, seq = None, []
        for t in best[b, : int(lengths[b])].tolist():
            if t != prev and t != blank:
                seq.append(t)
            prev = t
        out.append(seq)
    return out


def greedy_decode(logits, lengths, tokenizer):
    return [tokenizer.decode(s) for s in greedy_ids(logits, lengths, tokenizer.blank_id)]
