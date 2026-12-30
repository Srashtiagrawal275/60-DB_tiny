"""Score one private recording against a manually verified UTF-8 reference."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import edit_distance


def score(hyp, ref):
    text = ref.strip()
    if not text:
        raise ValueError("A verified nonempty reference is required")
    return dict(words=len(text.split()), chars=len(text),
                WER=100*edit_distance(text.split(), hyp.split())/len(text.split()),
                CER=100*edit_distance(text, hyp.strip())/len(text))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wav", type=Path)
    p.add_argument("language", choices=["hi","hi-en","en"])
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    parity = json.loads(args.wav.with_suffix(".parity.json").read_text(encoding="utf8"))
    ref = args.reference.read_text(encoding="utf-8-sig")
    scores = {k: score(parity[k], ref) for k in ("capture","replay","offline") if parity[k] is not None}
    with args.wav.with_suffix(".scores.json").open("x",encoding="utf8") as f:
        json.dump(dict(language=args.language, scores=scores), f, indent=2)
    print(scores)

