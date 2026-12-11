"""D8a data preparation (owner-approved design 2026-12-10; training NOT approved).

D8a = D6 training set (v1_d6_cv_train) with part of the Hindi replaced by Common Voice HINDI, so that the CV
channel carries both languages. English and Hinglish are byte-identical to D6; per-language hours unchanged.
  * Hindi removal: in every Kathbath speaker / Shrutilipi group, seeded, keep clips until the kept share reaches
    f = 1 - H/Hindi_hours (H = CV English hours in D6 = 1.831 h) -> removed ~= H, spread over all groups.
  * CV Hindi (already packed: v1_cv27_hi_probe, 352 speakers, 3.80 h; D9 download, same filters as CV English):
    whole speakers, gender-stratified, seeded -> TRAIN until the removed Hindi hours are matched; all remaining
    speakers -> v1_cv27_hi_test (evaluation only; speaker-disjoint; never training/selection).
No audio is copied: new sets are index-only (pcm_set = existing packed sets).
Default = dry run (writes data/d8a/ only). --publish writes packed/v1_d8a_train + v1_cv27_hi_test (new; no overwrite).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED, SR = 20261210, 16000
OUT = ROOT / "data/d8a"


def H(L):
    return sum(i["n"] for i in L) / SR / 3600


def main():
    publish = "--publish" in sys.argv
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    rng = random.Random(SEED)
    d6 = [json.loads(l) for l in open(packed / "v1_d6_cv_train.jsonl", encoding="utf-8")]
    cvhi = [json.loads(l) for l in open(packed / "v1_cv27_hi_probe.jsonl", encoding="utf-8")]
    target = H([i for i in d6 if i["source"] == "en_cv27_india"])            # 1.831 h
    hindi = [i for i in d6 if i["language"] == "hi"]
    f_keep = 1 - target / H(hindi)
    groups = defaultdict(list)
    for i in hindi:
        groups[(i["source"], i["group"])].append(i)
    keep_ids, removed = set(), []
    for g in sorted(groups):
        its = sorted(groups[g], key=lambda x: x["id"]); rng.shuffle(its)
        tot, acc = sum(x["n"] for x in its), 0
        for x in its:
            if acc < f_keep * tot:
                keep_ids.add(x["id"]); acc += x["n"]
            else:
                removed.append(x)
    removed_h = H(removed)
    base = [i for i in d6 if i["language"] != "hi" or i["id"] in keep_ids]
    # CV Hindi speaker split, gender-stratified
    spk = defaultdict(list)
    for i in cvhi:
        spk[i["group"]].append(i)
    g_of = {s: Counter(x["gender"] for x in v).most_common(1)[0][0] for s, v in spk.items()}
    hrs = {s: H(v) for s, v in spk.items()}
    tot_g = defaultdict(float)
    for s in spk:
        tot_g[g_of[s]] += hrs[s]
    train_spk, got = set(), defaultdict(float)
    for g in sorted(tot_g):
        quota = removed_h * tot_g[g] / sum(tot_g.values())
        pool = sorted(s for s in spk if g_of[s] == g); rng.shuffle(pool)
        for s in pool:
            if got[g] + hrs[s] / 2 > quota:
                continue
            train_spk.add(s); got[g] += hrs[s]
    pcm = lambda i: {**i, "pcm_set": "v1_cv27_hi_probe"}
    cv_tr = [pcm(i) for i in cvhi if i["group"] in train_spk]
    tr_sent = {i["text"] for i in cv_tr}
    cv_te_all = [pcm(i) for i in cvhi if i["group"] not in train_spk]
    cv_te = [i for i in cv_te_all if i["text"] not in tr_sent]      # test sentences never heard in training
    test_dropped_same_sentence = [i["id"] for i in cv_te_all if i["text"] in tr_sent]
    man = base + cv_tr
    by = lambda L, k: {a: round(H([i for i in L if i[k] == a]), 3) for a in sorted({i[k] for i in L})}
    tr_txt, te_txt = {i["text"] for i in cv_tr}, {i["text"] for i in cv_te}
    vt_txt = set()
    for n in ("v1_val", "v1_val_clean"):
        vt_txt |= {json.loads(l)["text"] for l in open(packed / f"{n}.jsonl", encoding="utf-8")}
    summ = {"status": "DRY RUN" if not publish else "PUBLISHED", "seed": SEED,
            "hindi_keep_fraction_per_group": round(f_keep, 4), "hindi_hours_removed": round(removed_h, 3),
            "hindi_clips_removed": len(removed), "hindi_removed_by_source": by(removed, "source"),
            "hindi_groups": len(groups), "cv_hi_test_dropped_sentence_in_train": test_dropped_same_sentence,
            "hindi_groups_after": len({(i["source"], i["group"]) for i in base if i["language"] == "hi"}),
            "cv_hindi_train": {"clips": len(cv_tr), "hours": round(H(cv_tr), 3), "speakers": len(train_spk),
                               "gender_hours": by(cv_tr, "gender")},
            "cv_hindi_test": {"clips": len(cv_te), "hours": round(H(cv_te), 3),
                              "speakers": len({i["group"] for i in cv_te}), "gender_hours": by(cv_te, "gender")},
            "d8a_hours_by_language": by(man, "language"), "d6_hours_by_language": by(d6, "language"),
            "d8a_hours_by_source": by(man, "source"), "d8a_total_hours": round(H(man), 3), "d8a_items": len(man),
            "checks": {"speaker_overlap_cvhi_train_test": len(train_spk & {i["group"] for i in cv_te}),
                       "cvhi_train_sentences_also_in_test": len(tr_txt & te_txt),
                       "cvhi_sentences_in_val_sets": len((tr_txt | te_txt) & vt_txt),
                       "english_and_hinglish_identical_to_d6": [i for i in man if i["language"] != "hi"] ==
                                                                [i for i in d6 if i["language"] != "hi"],
                       "duplicate_ids": len(man) - len({i["id"] for i in man}),
                       "svarah_items": sum("svarah" in i["source"] for i in man)}}
    OUT.mkdir(parents=True, exist_ok=True)
    for fn, L in (("d8a_train_manifest.jsonl", man), ("cv_hi_test.jsonl", cv_te), ("removed_hindi.jsonl", removed)):
        with open(OUT / fn, "w", encoding="utf-8") as f:
            for i in L:
                f.write(json.dumps(i, ensure_ascii=False) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    if publish:
        for n, L in (("v1_d8a_train", man), ("v1_cv27_hi_test", cv_te)):
            for e in (".jsonl", ".meta.json"):
                assert not (packed / f"{n}{e}").exists(), f"{n}{e} exists"
            (packed / f"{n}.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in L), encoding="utf-8")
            (packed / f"{n}.meta.json").write_text(json.dumps({"name": n, "index_only": True, "clips": len(L),
                "hours": round(H(L), 4), "script": "scripts/d8a_prepare.py", "proposal": "docs/D8_PROPOSAL.md"}, indent=1),
                encoding="utf-8")
        print("published v1_d8a_train, v1_cv27_hi_test")


if __name__ == "__main__":
    main()
