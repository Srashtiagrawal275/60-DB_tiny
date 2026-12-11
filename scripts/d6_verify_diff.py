"""Read-only check that D6-CV differs from D4 ONLY in the English training-source composition (owner 2026-12-09).

1 Config: parsed YAML of configs/rc_d6_cv_english.yaml vs configs/rc_d4_lr1e-4.yaml -> the only differing keys
  must be {train, out_dir}.
2 Data: the D6 manifest (proposal in data/d6_cv/, or the packed v1_d6_cv_train once it exists) vs v1_e2_train_clean:
  * every non-CV item must be identical to its D4 item (all fields; pcm_set/offset point at the D4 audio)
  * the D4 items missing from D6 must all be NPTEL and equal data/d6_cv/removed_nptel.jsonl
  * every added item must be language en, source en_cv27_india
  * transcript changes: CV items whose text differs from tn-v1(raw_text) must be exactly the documented ones
    (curly-apostrophe pre-step; owner correction #4)
Writes nothing except data/d6_cv/verify_diff.json.  Usage: python scripts/d6_verify_diff.py [--packed]
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.text.normalize import normalize_for_asr  # noqa: E402


def main():
    packed = Path(yaml.safe_load(open(ROOT / "configs/data.yaml", encoding="utf-8"))["data_root"]) / "packed"
    c4 = yaml.safe_load(open(ROOT / "configs/rc_d4_lr1e-4.yaml", encoding="utf-8"))
    c6 = yaml.safe_load(open(ROOT / "configs/rc_d6_cv_english.yaml", encoding="utf-8"))
    cfg_diff = {k: (c4.get(k), c6.get(k)) for k in sorted(set(c4) | set(c6)) if c4.get(k) != c6.get(k)}
    d4 = {j["id"]: j for j in map(json.loads, open(packed / "v1_e2_train_clean.jsonl", encoding="utf-8"))}
    src = packed / "v1_d6_cv_train.jsonl" if "--packed" in sys.argv else ROOT / "data/d6_cv/d6_cv_train_manifest_PROPOSAL.jsonl"
    d6 = [json.loads(l) for l in open(src, encoding="utf-8")]
    removed = {json.loads(l)["id"] for l in open(ROOT / "data/d6_cv/removed_nptel.jsonl", encoding="utf-8")}
    changed_base, added_bad, text_changes = [], [], []
    ids6 = set()
    for it in d6:
        ids6.add(it["id"])
        if it["id"] in d4:
            ref = {**d4[it["id"]], "pcm_set": "v1_e2_train_clean"}
            if {k: v for k, v in it.items()} != ref:
                changed_base.append(it["id"])
        else:
            if it["language"] != "en" or it["source"] != "en_cv27_india":
                added_bad.append(it["id"])
            if it["text"] != normalize_for_asr(it["raw_text"]):
                text_changes.append({"id": it["id"], "raw": it["raw_text"], "text": it["text"],
                                     "owner_correction": "text_before_review" in it})
    missing = set(d4) - ids6
    ok_cfg = set(cfg_diff) == {"train", "out_dir"}
    ok_data = (not changed_base and not added_bad and missing == removed
               and all(d4[i]["source"] == "en_nptel" for i in missing))
    expected = all(t["owner_correction"] or ("’" in t["raw"] or "‘" in t["raw"]) for t in text_changes)
    lang = lambda L: {g: round(sum(i["n"] for i in L if i["language"] == g) / 16000 / 3600, 3) for g in ("en", "hi", "hi-en")}
    out = {"manifest_checked": str(src), "config_diff": cfg_diff, "config_only_train_and_out_dir": ok_cfg,
           "d4_items": len(d4), "d6_items": len(d6), "base_items_changed": len(changed_base),
           "removed_items": len(missing), "removed_all_nptel_and_as_documented": missing == removed and all(d4[i]["source"] == "en_nptel" for i in missing),
           "added_items": len(d6) - (len(d4) - len(missing)), "added_items_not_en_cv": len(added_bad),
           "cv_text_differs_from_plain_tn_v1": len(text_changes),
           "all_text_differences_documented": expected, "text_differences": text_changes,
           "hours_by_language_d4": lang(list(d4.values())), "hours_by_language_d6": lang(d6),
           "VERDICT": "ONLY INTENDED CHANGE" if ok_cfg and ok_data and expected else "UNEXPECTED DIFFERENCE"}
    (ROOT / "data/d6_cv/verify_diff.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "text_differences"}, indent=1, ensure_ascii=False))
    for t in text_changes:
        print(" ", "OWNER" if t["owner_correction"] else "APOS ", t["raw"], "->", t["text"])


if __name__ == "__main__":
    main()
