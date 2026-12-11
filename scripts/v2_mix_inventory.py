"""Read-only: hours / clips / speaker-groups per source in every packed manifest, and
speaker-group overlap between training pools and test/dev sets. Writes nothing except stdout."""
import json, collections, glob, os, sys
P = "D:/STT-60db-data/packed/"
def load(n): return [json.loads(l) for l in open(P + n + ".jsonl", encoding="utf-8")]
names = sorted(os.path.basename(f)[:-6] for f in glob.glob(P + "*.jsonl"))
groups = {}
for n in names:
    rows = load(n)
    h = collections.Counter(); c = collections.Counter(); g = collections.defaultdict(set)
    for d in rows:
        s = d["source"]; c[s] += 1; h[s] += d.get("n", 0) / 16000; g[s].add(d.get("group"))
    groups[n] = g
    print(f"{n:32s}", "; ".join(f"{s} {c[s]} clips {h[s]/3600:.1f} h {len(g[s])} grp" for s in sorted(c)))
tests = [n for n in names if "test" in n or n.endswith("_dev") or n in ("v1_val", "v1_val_clean")]
print("\n== group overlap: v1_train / v1_d8a_train vs test/dev sets")
for tr in ("v1_train", "v1_d8a_train", "v1_cv27_india_v2", "v1_cv27_hi_probe"):
    for te in tests:
        for s in groups[tr]:
            if s in groups[te]:
                ov = groups[tr][s] & groups[te][s] - {None}
                if ov: print(f"  {tr} x {te} [{s}]: {len(ov)} shared groups")
