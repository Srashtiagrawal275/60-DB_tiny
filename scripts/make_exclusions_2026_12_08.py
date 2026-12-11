"""Training exclusions approved by the owner on 2026-12-08. Read-only on all existing data and sets.

Excluded (APPROVED):
  A  iv_unintelligible_tag   : every IndicVoices training clip whose raw transcript contains <unintelligible>
                               (normalization turned the tag into the Latin word "unintelligible").
  B  ctc_infeasible_repeats  : clips of the 363 h pool that the trainer keeps (tokens <= encoder frames) but CTC
                               cannot align once adjacent repeated tokens are counted (tokens + repeats > frames,
                               preset h_v1_4x, codepoint tokenizer). They train with zero loss
                               (zero_infinity=True). NPTEL transcripts are correct (alignment score p50 0.97);
                               the speech is faster than the 40 ms frame rate allows, so no correction is possible.
Listed but NOT excluded (needs a decision): C  nptel_editorial_placeholder — "(Refer Time: mm:ss)",
  "[vocalized noise]", "[laughter]", "[FL]" turned into ordinary words.
Outputs (new files only; nothing existing is changed):
  data/exclusions/exclusions_2026-12-08.jsonl   one line per excluded clip: id, source, group, reason, detail
  data/exclusions/proposed_2026-12-08.jsonl     category C (not applied)
  data/exclusions/summary_2026-12-08.json
  <packed>/v1_hi_iv_clean_v2.jsonl (+meta)       = v1_hi_iv_clean minus A
  <packed>/v1_clean_pool_hi143_v2.jsonl (+meta)  = v1_clean_pool_hi143 minus A and B
Usage: .venv310gpu/Scripts/python scripts/make_exclusions_2026_12_08.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
ED = re.compile(r"\((?:refer|ref)\s*time[^)]*\)|\[(?:vocalized noise|noise|fl|music|laughter|inaudible|unclear|crosstalk)"
                r"[^\]]*\]", re.I)


def load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def stats(items):
    by_lang, by_src, spk = defaultdict(float), defaultdict(float), defaultdict(set)
    for it in items:
        by_lang[it["language"]] += it["n"] / SR / 3600
        by_src[it["source"]] += it["n"] / SR / 3600
        spk[it["source"]].add(it["group"])
    return {"clips": len(items), "hours": round(sum(by_lang.values()), 3),
            "hours_by_language": {k: round(v, 2) for k, v in sorted(by_lang.items())},
            "hours_by_source": {k: round(v, 2) for k, v in sorted(by_src.items())},
            "groups_by_source": {k: len(v) for k, v in sorted(spk.items())}}


def write_set(d, name, items, meta_extra):
    for ext in (".jsonl", ".meta.json", ".pcm"):
        assert not (d / f"{name}{ext}").exists(), f"{name}{ext} exists; refusing to overwrite"
    with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    meta = {"name": name, "index_only": True, "pcm_sets": sorted({it["pcm_set"] for it in items}), **stats(items),
            "sample_rate": SR, "text_normalization": "tn-v1", "script": "scripts/make_exclusions_2026_12_08.py",
            **meta_extra}
    (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main():
    d = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    xd = ROOT / "data/exclusions"
    xd.mkdir(parents=True, exist_ok=True)
    assert not (xd / "exclusions_2026-12-08.jsonl").exists(), "exclusions already written; refusing to overwrite"
    audit = {}
    for line in open(ROOT / "data/audit/clip_audit.jsonl", encoding="utf-8"):
        r = json.loads(line)
        audit[r["id"]] = r

    excl, proposed = {}, []
    for it in load(d / "v1_train.jsonl"):  # A: all IndicVoices training clips with the tag
        if it["source"] == "hi_indicvoices" and "<unintelligible>" in it["raw_text"]:
            excl[it["id"]] = {"id": it["id"], "source": it["source"], "group": it["group"],
                              "reason": "iv_unintelligible_tag",
                              "detail": f"{it['raw_text'].count('<unintelligible>')} tag(s); normalized text contains "
                                        f"'unintelligible'"}
    pool = load(d / "v1_clean_pool_hi143.jsonl")
    for it in pool:  # B: same length limits as the trainer (0.5-20 s) and the trainer's own token filter
        r = audit[it["id"]]
        if it["id"] in excl or not (0.5 * SR <= it["n"] <= 20 * SR):
            continue
        if 0 < r["tokens"] <= r["frames"] and r["ctc_need"] > r["frames"]:
            excl[it["id"]] = {"id": it["id"], "source": it["source"], "group": it["group"],
                              "reason": "ctc_infeasible_repeats",
                              "detail": f"tokens {r['tokens']} + repeats {r['repeats']} > encoder frames {r['frames']} "
                                        f"({r['dur']} s, {round(r['chars'] / r['dur'], 1)} chars/s)"}
        m = ED.findall(it.get("raw_text", ""))
        if m and it["id"] not in excl:
            proposed.append({"id": it["id"], "source": it["source"], "group": it["group"],
                             "reason": "nptel_editorial_placeholder", "detail": m, "raw_text": it["raw_text"]})

    with open(xd / "exclusions_2026-12-08.jsonl", "w", encoding="utf-8") as f:
        for e in sorted(excl.values(), key=lambda e: (e["reason"], e["id"])):
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(xd / "proposed_2026-12-08.jsonl", "w", encoding="utf-8") as f:
        for e in proposed:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    iv = load(d / "v1_hi_iv_clean.jsonl")
    iv2 = [it for it in iv if it["id"] not in excl]
    m_iv = write_set(d, "v1_hi_iv_clean_v2", iv2, {"parent": "v1_hi_iv_clean", "removed": len(iv) - len(iv2),
                                                   "exclusions": "data/exclusions/exclusions_2026-12-08.jsonl"})
    pool2 = [it for it in pool if it["id"] not in excl]
    m_pool = write_set(d, "v1_clean_pool_hi143_v2", pool2, {"parent": "v1_clean_pool_hi143",
                                                            "removed": len(pool) - len(pool2),
                                                            "exclusions": "data/exclusions/exclusions_2026-12-08.jsonl"})
    pool_ids = {it["id"] for it in pool}
    summ = {"excluded_total": len(excl),
            "by_reason": dict(Counter(e["reason"] for e in excl.values())),
            "by_reason_and_source": dict(Counter(f"{e['reason']}|{e['source']}" for e in excl.values())),
            "excluded_that_were_in_hi143_pool": dict(Counter(e["reason"] for e in excl.values() if e["id"] in pool_ids)),
            "proposed_not_applied": dict(Counter(e["reason"] for e in proposed)),
            "v1_hi_iv_clean": stats(iv), "v1_hi_iv_clean_v2": {k: m_iv[k] for k in ("clips", "hours", "groups_by_source")},
            "v1_clean_pool_hi143": stats(pool), "v1_clean_pool_hi143_v2": {k: m_pool[k] for k in
                                                                        ("clips", "hours", "hours_by_language",
                                                                         "hours_by_source", "groups_by_source")}}
    (xd / "summary_2026-12-08.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
