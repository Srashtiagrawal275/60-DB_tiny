"""Read-only: MUCS suitability for breaking the channel shortcut. Reads packed manifests only."""
import json, re, sys, collections
P = "D:/STT-60db-data/packed/"
def load(n): return [json.loads(l) for l in open(P + n + ".jsonl", encoding="utf-8")]
tr = [d for d in load("v1_train") if d["source"] == "hien_mucs_v1"]
te = load("v1_test_mucs")
rc = {n: sum(1 for d in load(n) if d["source"] == "hien_mucs_v1") for n in ["v1_d8a_train", "v1_d6_cv_train"]}
def stats(rows, name):
    h = sum(d.get("n", 0) for d in rows) / 16000 / 3600
    cat = collections.Counter(); latw = totw = 0; dur_by = collections.Counter()
    for d in rows:
        w = d["text"].split(); l = sum(1 for x in w if re.search("[A-Za-z]", x)); latw += l; totw += len(w)
        f = l / max(len(w), 1)
        c = "only Devanagari" if l == 0 else "mostly English (>=70% words)" if f >= .7 else "mixed"
        cat[c] += 1; dur_by[c] += d.get("n", 0) / 16000 / 3600
    spk = {d["group"] for d in rows}; txt = collections.Counter(d["text"] for d in rows)
    print(f"\n== {name}: {len(rows)} clips, {h:.1f} h, {len(spk)} speakers, English-word share {100*latw/max(totw,1):.1f}%")
    for c, k in cat.most_common(): print(f"   {c:30s} {k:6d} clips {100*k/len(rows):5.1f}%  {dur_by[c]:.1f} h")
    print(f"   distinct transcripts {len(txt)} ({100*len(txt)/len(rows):.1f}%), most repeated x{txt.most_common(1)[0][1]}")
    return spk
a = stats(tr, "MUCS in v1_train (full pool)"); b = stats(te, "MUCS test")
print("\nspeaker overlap train/test:", len(a & b)); print("MUCS clips in rootcause trains:", rc)
