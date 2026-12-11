"""Select the cleanest IndicVoices Hindi clips (owner request 2026-12-08) + listening samples for owner review.

Input: data/iv_quality_v2.jsonl (scripts/iv_quality_score.py) and the IndicVoices items of packed v1_train.
Rule (signal-only, thresholds chosen against the clean sources' measured SNR medians: Kathbath 37, NPTEL 35 dB):
  snr_db >= 35, 6 <= cps <= 20 (chars/s of active speech), active_frac >= 0.4, dsil_frac <= 0.1, dur >= 1 s;
  at most 300 s per speaker (seeded random clips) to keep speaker variety.
(hf_ratio was measured but is NOT used: clean NPTEL scores as "narrowband" too.)
Outputs
  <packed>/v1_hi_iv_clean.jsonl + .meta.json : index-only set (audio stays in v1_train.pcm, "pcm_set")
  exports/iv_clean_samples/kept_XX_*.wav, rejected_XX_*.wav + index.tsv (scores + transcript) for listening
Usage: .venv310gpu/Scripts/python scripts/iv_select_clean.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
SR, SEED, NAME = 16000, 1234, "v1_hi_iv_clean"
SNR_MIN, CPS, ACT_MIN, DSIL_MAX, DUR_MIN, SPK_CAP_S = 35.0, (6.0, 20.0), 0.4, 0.1, 1.0, 300.0


def ok(q):
    return (q["snr_db"] >= SNR_MIN and CPS[0] <= q["cps"] <= CPS[1] and q["active_frac"] >= ACT_MIN
            and q["dsil_frac"] <= DSIL_MAX and q["dur"] >= DUR_MIN)


def main():
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    for ext in (".jsonl", ".meta.json", ".pcm"):
        assert not (d / f"{NAME}{ext}").exists(), f"{NAME}{ext} exists; refusing to overwrite"
    qual = {}
    for line in open(ROOT / "data/iv_quality_v2.jsonl", encoding="utf-8"):
        q = json.loads(line)
        qual[q["id"]] = q
    items = {}
    for line in open(d / "v1_train.jsonl", encoding="utf-8"):
        it = json.loads(line)
        if it["source"] == "hi_indicvoices":
            items[it["id"]] = it
    assert set(items) == set(qual), "quality file does not match v1_train IndicVoices clips"

    rng = random.Random(SEED)
    by_spk = defaultdict(list)
    for i, q in qual.items():
        if ok(q):
            by_spk[q["group"]].append(i)
    kept = []
    for spk in sorted(by_spk):
        ids = sorted(by_spk[spk])
        rng.shuffle(ids)
        tot = 0.0
        for i in ids:
            if tot >= SPK_CAP_S:
                break
            kept.append(i)
            tot += qual[i]["dur"]
    kept_set = set(kept)
    out = sorted((dict(items[i], pcm_set="v1_train") for i in kept), key=lambda it: it["id"])
    with open(d / f"{NAME}.jsonl", "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    scen = Counter()
    for i in kept:
        scen[qual[i]["scenario"]] += qual[i]["dur"] / 3600
    meta = {"name": NAME, "index_only": True, "pcm_sets": ["v1_train"], "clips": len(out),
            "hours": round(sum(it["n"] for it in out) / SR / 3600, 3), "speakers": len({it["group"] for it in out}),
            "hours_by_scenario": {k: round(v, 2) for k, v in sorted(scen.items())},
            "rule": {"snr_db_min": SNR_MIN, "cps": CPS, "active_frac_min": ACT_MIN, "dsil_frac_max": DSIL_MAX,
                     "dur_min": DUR_MIN, "per_speaker_cap_s": SPK_CAP_S, "seed": SEED},
            "pool_clips": len(qual), "pool_hours": round(sum(q["dur"] for q in qual.values()) / 3600, 2),
            "text_normalization": "tn-v1", "script": "scripts/iv_select_clean.py"}
    (d / f"{NAME}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- listening samples: 10 kept per scenario + 10 rejected (5 just below the SNR bar, 5 random) ----
    ex = ROOT / "exports/iv_clean_samples"
    ex.mkdir(parents=True, exist_ok=False)
    pcm = np.memmap(d / "v1_train.pcm", dtype="<i2", mode="r")
    picks = []
    for s in ("Read", "Extempore", "Conversation"):
        pool = sorted(i for i in kept if qual[i]["scenario"] == s and qual[i]["dur"] >= 2.0)
        picks += [("kept", i) for i in rng.sample(pool, min(10, len(pool)))]
    rej = sorted(i for i in qual if i not in kept_set and qual[i]["dur"] >= 2.0)
    near = sorted(i for i in rej if 28 <= qual[i]["snr_db"] < SNR_MIN and CPS[0] <= qual[i]["cps"] <= CPS[1])
    picks += [("rejected", i) for i in rng.sample(near, 5)] + [("rejected", i) for i in rng.sample(rej, 5)]
    with open(ex / "index.tsv", "w", encoding="utf-8") as f:
        f.write("file\tstatus\tscenario\tsnr_db\tcps\tdur\ttranscript\n")
        for k, (status, i) in enumerate(picks):
            it, q = items[i], qual[i]
            fn = f"{status}_{k:02d}_{q['scenario']}.wav"
            sf.write(ex / fn, np.asarray(pcm[it["offset"]: it["offset"] + it["n"]]), SR, subtype="PCM_16")
            f.write(f"{fn}\t{status}\t{q['scenario']}\t{q['snr_db']}\t{q['cps']}\t{q['dur']}\t{it['text']}\n")
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
