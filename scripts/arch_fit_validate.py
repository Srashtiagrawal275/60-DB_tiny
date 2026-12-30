"""Pre-run validation for the four-arm fit test (read-only). Writes <exp_dir>/validation.json.

Per arm: clips after each trainer's length filter, clips each trainer would drop as CTC-infeasible
(tokens > encoder frames) or empty, token counts / target lengths per language, <unk> count,
blank never in targets, exact decode(encode(text)) round trip, manifest + tokenizer hashes,
audio sanity (16 kHz int16 mono packed PCM, lengths), and the arm's parameter count.
"""
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from src.data.packed import PackedAudio, feature_lengths  # noqa: E402
from src.text.tokenizer import Tokenizer  # noqa: E402

PACKED = Path("D:/STT-60db-data/packed")


def model_for(cfg):
    if cfg.get("model_family") in ("hybrid", "dscnn_gru"):
        from src.models.dscnn_gru import DSCNNGRUCTC
        from src.models.hybrid_rnnt_ctc import HybridRNNTCTC
        f = cfg["model_family"]
        mcfg = yaml.safe_load(open(ROOT / {"hybrid": "configs/model_hybrid.yaml", "dscnn_gru": "configs/model.yaml"}[f]))
        cls = {"hybrid": HybridRNNTCTC, "dscnn_gru": DSCNNGRUCTC}[f]
        return lambda V: cls(80, V, **mcfg["presets"][cfg["preset"]]), "train.py"
    from src.models.zipformer2.asr_model import Zipformer2Transducer
    preset = yaml.safe_load(open(ROOT / "configs/model_zipformer2.yaml"))["presets"][cfg["preset"]]
    return lambda V: Zipformer2Transducer(80, V, **preset), "train_arch.py"


def main(exp_dir, cfg_paths):
    exp = ROOT / exp_dir
    rep = {"arms": {}}
    ids_by_arm = {}
    for cp in cfg_paths:
        cfg = yaml.safe_load(open(cp, encoding="utf-8"))
        name = Path(cp).stem
        ds = PackedAudio(PACKED, cfg["train"], max_seconds=cfg.get("max_train_seconds", 20.0),
                         min_seconds=cfg.get("min_seconds", 0.5))
        raw = [json.loads(line) for line in open(PACKED / f"{cfg['train']}.jsonl", encoding="utf-8")]
        tok = Tokenizer.load(ROOT / cfg["tokenizer_artifact"])
        rec = tok.record()
        build, trainer = model_for(cfg)
        m = build(len(tok))
        olen = m.output_lengths(feature_lengths(torch.tensor([it["n"] for it in ds.items]))).tolist()
        per = defaultdict(lambda: {"clips": 0, "tokens": [], "unk": 0, "infeasible": 0, "empty": 0,
                                   "frames_per_token": []})
        rt_fail, blank_in_targets, kept = 0, 0, []
        for it, o in zip(ds.items, olen):
            ids = tok.encode(it["text"])
            p = per[it["language"]]
            p["clips"] += 1
            p["tokens"].append(len(ids))
            p["unk"] += sum(1 for i in ids if i == tok.unk_id)
            blank_in_targets += sum(1 for i in ids if i == tok.blank_id)
            rt_fail += int(tok.decode(ids) != it["text"])
            if not ids:
                p["empty"] += 1
            elif len(ids) > o:
                p["infeasible"] += 1
            else:
                kept.append(it["id"])
            if ids:
                p["frames_per_token"].append(o / len(ids))
        ids_by_arm[name] = kept
        rep["arms"][name] = {
            "trainer": trainer, "model_family": cfg.get("model_family", "zipformer2"), "preset": cfg["preset"],
            "params": m.num_params(), "tokenizer": cfg["tokenizer_artifact"], "vocab": len(tok),
            "blank_id": tok.blank_id, "unk_id": tok.unk_id,
            "tokenizer_sha256": rec.get("sha256_itos") or rec.get("sha256_model"),
            "manifest_lines": len(raw), "after_length_filter": len(ds.items), "trained_clips": len(kept),
            "dropped_infeasible_or_empty": len(ds.items) - len(kept), "roundtrip_failures": rt_fail,
            "blank_in_targets": blank_in_targets,
            "per_language": {L: {"clips": p["clips"], "tokens_total": sum(p["tokens"]),
                                 "target_len_mean": round(statistics.mean(p["tokens"]), 2),
                                 "target_len_max": max(p["tokens"]), "unk": p["unk"], "empty": p["empty"],
                                 "infeasible": p["infeasible"],
                                 "frames_per_token_min": round(min(p["frames_per_token"]), 3),
                                 "frames_per_token_median": round(statistics.median(p["frames_per_token"]), 3)}
                             for L, p in sorted(per.items())}}
    cfg = yaml.safe_load(open(cfg_paths[0], encoding="utf-8"))
    raw = [json.loads(line) for line in open(PACKED / f"{cfg['train']}.jsonl", encoding="utf-8")]
    ids = [it["id"] for it in raw]
    ds = PackedAudio(PACKED, cfg["train"])
    lens_ok = all(len(ds.wav(i)) == it["n"] for i, it in enumerate(ds.items))
    peak = max(float(abs(ds.wav(i)).max()) for i in range(len(ds.items)))
    rep["dataset"] = {"manifest": str(PACKED / f"{cfg['train']}.jsonl"),
                      "sha256": hashlib.sha256((PACKED / f"{cfg['train']}.jsonl").read_bytes()).hexdigest(),
                      "clips": len(raw), "unique_ids": len(set(ids)), "duplicate_ids": len(ids) - len(set(ids)),
                      "unique_texts": len({it["text"] for it in raw}),
                      "minutes": round(sum(it["n"] for it in raw) / 16000 / 60, 2),
                      "by_language": {L: {"clips": sum(1 for it in raw if it["language"] == L),
                                          "minutes": round(sum(it["n"] for it in raw if it["language"] == L) / 16000 / 60, 2)}
                                      for L in sorted({it["language"] for it in raw})},
                      "pcm_sets": sorted({it["pcm_set"] for it in raw}),
                      "audio_format": "packed int16 PCM, 16 kHz mono (PackedAudio reads <i2, /32768)",
                      "all_lengths_read_back_exactly": lens_ok, "max_abs_sample": round(peak, 4),
                      "min_seconds": round(min(it["n"] for it in raw) / 16000, 2),
                      "max_seconds": round(max(it["n"] for it in raw) / 16000, 2)}
    sets = {k: set(v) for k, v in ids_by_arm.items()}
    rep["identical_trained_clip_sets"] = len({frozenset(s) for s in sets.values()}) == 1
    rep["clips_missing_per_arm_vs_manifest"] = {k: sorted(set(ids) - s) for k, s in sets.items()}
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "validation.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
