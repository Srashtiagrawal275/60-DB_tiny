"""Bit-for-bit check that the 2026-12-07 diagnostic additions do not change training.

Compares two run directories produced from the same training config (CPU, deterministic):
  * every logged training record (update, epoch, loss, lr, grad_norm, loss parts), timing fields excluded
  * every evaluation result (per-language CER/WER, macro, micro) at the same updates
  * the final last.ckpt: all model tensors (incl. CMVN), all optimizer state tensors, GradScaler, loop state,
    torch CPU RNG state
Exits 1 on the first difference. Usage: python scripts/verify_no_behavior_change.py <runA> <runB>
"""
import json
import sys
from pathlib import Path

import torch

TIMING = {"sec_per_update", "elapsed_min"}


def records(run):
    tr, ev = [], []
    for line in open(Path(run) / "train_log.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if "eval_update" in r:
            if not r.get("start"):  # eval_at_start (log only) exists only in the diagnostics run
                ev.append({k: r[k] for k in ("eval_update", "epoch", "per_language", "macro", "micro", "best")})
        else:
            tr.append({k: v for k, v in r.items() if k not in TIMING})
    return tr, ev


def tensors_equal(a, b, path=""):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b), path
    if isinstance(a, dict):
        if set(a) != set(b):
            return False, f"{path} keys {sorted(set(a) ^ set(b))}"
        for k in a:
            ok, p = tensors_equal(a[k], b[k], f"{path}.{k}")
            if not ok:
                return False, p
        return True, path
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False, f"{path} length"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, p = tensors_equal(x, y, f"{path}[{i}]")
            if not ok:
                return False, p
        return True, path
    return a == b, path


def main():
    a, b = sys.argv[1], sys.argv[2]
    ta, ea = records(a)
    tb, eb = records(b)
    checks = []
    checks.append(("training records", len(ta), ta == tb))
    checks.append(("evaluation records", len(ea), ea == eb))
    ca = torch.load(Path(a) / "last.ckpt", map_location="cpu", weights_only=False)
    cb = torch.load(Path(b) / "last.ckpt", map_location="cpu", weights_only=False)
    for key in ("model", "opt", "scaler", "state", "torch_rng"):
        ok, where = tensors_equal(ca[key], cb[key], key)
        n = len(ca[key]) if hasattr(ca[key], "__len__") else 1
        checks.append((f"last.ckpt[{key}]", n, ok if ok else f"DIFF at {where}"))
    bad = False
    for name, n, ok in checks:
        print(f"{'OK  ' if ok is True else 'FAIL'} {name} ({n} items){'' if ok is True else ': ' + str(ok)}")
        bad |= ok is not True
    print(f"final update {ca['state']['update']} vs {cb['state']['update']}; "
          f"last loss {ta[-1]['loss'] if ta else None} vs {tb[-1]['loss'] if tb else None}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
