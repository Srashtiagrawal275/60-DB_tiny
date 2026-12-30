
"""V5 step 3 (2026-12-18, docs/ACCURACY_IMPROVEMENT_PLAN_SIMPLE.md rev 2): widen the RNN-T predictor context from 2 to
N tokens (letters) WITHOUT changing what the model outputs today.

The stateless predictor is embedding -> grouped Conv1d(kernel = context_size) over the last context_size tokens. Kernel
tap j multiplies token (t - K + 1 + j), so the most recent token is the LAST tap. The new kernel keeps the 2 trained
taps in the last 2 positions and sets the older taps to 0, so the function is identical at the start; training can then
learn to use the older letters. Parameter cost: 256 x 4 x (N - 2) weights (N = 8: +6,144 numbers, < 0.03 MB INT8).

Checks (all must pass, else nothing is written):
  1. every non-predictor tensor copied bit-exactly;
  2. predictor output equal up to float rounding (max abs diff < 1e-4) for 2,000 random token histories;
  3. greedy RNN-T transcripts identical on 200 Vaani test clips (old model vs widened model).
Output: <out>.ckpt with model weights only (no optimizer state: its moments are batched by tensor shape and cannot be
widened safely, so the next run starts a fresh optimizer with warm-up), meta.preset.context_size = N,
meta.config.model_overrides = {"context_size": N}, provenance of the source checkpoint.

    .venv310gpu/Scripts/python scripts/v5_widen_predictor.py <src.ckpt> <out.ckpt> [N=8]
"""
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio.features import LogMel  # noqa: E402
from src.data.packed import PackedAudio, feature_lengths  # noqa: E402
from src.models.zipformer2.asr_model import Zipformer2Transducer  # noqa: E402


def build(preset, vocab, n_mels):
    return Zipformer2Transducer(n_mels, vocab, **preset).eval()


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    assert not dst.exists(), f"{dst} exists; refusing to overwrite"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    mcfg = yaml.safe_load(open(ROOT / "configs/model_zipformer2.yaml", encoding="utf-8"))
    n_mels, vocab = mcfg["features"]["n_mels"], ck["meta"]["vocab"]
    old_p = dict(ck["meta"]["preset"])
    K = old_p["context_size"]
    assert N > K, (N, K)
    new_p = {**old_p, "context_size": N}
    old, new = build(old_p, vocab, n_mels), build(new_p, vocab, n_mels)
    old.load_state_dict(ck["model"])
    sd = dict(ck["model"])
    w = sd["decoder.conv.weight"]
    nw = torch.zeros(w.shape[0], w.shape[1], N, dtype=w.dtype)
    nw[:, :, N - K:] = w
    sd["decoder.conv.weight"] = nw
    new.load_state_dict(sd)
    # 1. everything else bit-exact
    for k, v in new.state_dict().items():
        if k != "decoder.conv.weight":
            assert torch.equal(v, ck["model"][k]), k
    # 2. predictor output on random histories (incl. start padding -1)
    g = torch.Generator().manual_seed(0)
    hist = torch.randint(2, vocab, (2000, N), generator=g)
    for i in range(0, 2000, 7):
        hist[i, : random.Random(i).randint(0, N - 1)] = -1
    with torch.no_grad():
        a = old._dec_step(hist[:, -K:])
        b = new._dec_step(hist)
    d_pred = float((a - b).abs().max())
    assert d_pred < 1e-4, d_pred  # float rounding only (extra zero terms in the sum)
    # 3. greedy transcripts on real test clips
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    old.to(dev); new.to(dev)
    feat = LogMel(n_mels).to(dev)
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    ds = PackedAudio(packed, "v3_eval_vaani")
    idx = random.Random(1).sample(range(len(ds.items)), 200)
    same = 0
    with torch.no_grad():
        for i in idx:
            wav = torch.from_numpy(ds.wav(i)).float()[None].to(dev)
            f = feat(wav); fl = feature_lengths(torch.tensor([wav.shape[1]])).to(dev)
            same += old.greedy_rnnt(f, fl)[0] == new.greedy_rnnt(f, fl)[0]
    assert same == len(idx), f"only {same}/{len(idx)} transcripts identical"
    meta = dict(ck["meta"])
    meta["preset"] = new_p
    meta["config"] = {**meta["config"], "model_overrides": {**(meta["config"].get("model_overrides") or {}),
                                                              "context_size": N}}
    meta["params"] = new.num_params()
    meta["widened_from"] = {"path": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                            "update": ck["state"]["update"], "context_size": [K, N],
                            "checks": {"other_tensors_bit_exact": True, "predictor_max_abs_diff": d_pred,
                                       "greedy_identical_clips": f"{same}/{len(idx)}"}}
    out = {"model": sd, "meta": meta, "state": ck["state"], "tokenizer": ck["tokenizer"]}
    torch.save(out, str(dst) + ".tmp")
    Path(str(dst) + ".tmp").replace(dst)
    print(json.dumps({"params_old": old.num_params(), "params_new": new.num_params(), **meta["widened_from"]},
                     indent=1))


if __name__ == "__main__":
    main()
