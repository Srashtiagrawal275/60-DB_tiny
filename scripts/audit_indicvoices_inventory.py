"""Audit the original local Hindi corpus. No IV-R access or transcript exports."""
from pathlib import Path
from collections import Counter
import json
base=Path(__file__).resolve().parents[1]
packed=Path('D:/STT-60db-data/packed')
def subset(path):
    with path.open(encoding='utf8') as f:
        return {d['id']:d for line in f if 'hi_indicvoices:' in line for d in [json.loads(line)] if d['id'].startswith('hi_indicvoices:')}
train=subset(base/'data/manifests/model2_v5_train_manual_filtered.jsonl')
old=subset(packed/'v4_full_w4.jsonl')
val=subset(packed/'v1_val.jsonl')
raw=subset(packed/'v1_train.jsonl')
q=subset(base/'data/iv_quality_v2.jsonl')
assert train.keys()<=q.keys()<=raw.keys()
def groups(data):return {d['group'] for d in data.values()}
def stats(ids):
    return dict(clips=len(ids),hours=round(sum(raw[k]['n'] for k in ids)/57600000,4),
        groups=len({raw[k]['group'] for k in ids}),scenarios=Counter(q[k]['scenario'] for k in ids))
ids=q.keys()-train.keys()-old.keys()
groups_seen=groups(train)|groups(old)|groups(val)
fresh={k for k in ids if raw[k]['group'] not in groups_seen}
result=dict(local_index=stats(q),manifest=stats(train),
    manifest_hain=sum(r['text_norm'].split().count('\u0939\u0948\u0902') for r in train.values()),
    manifest_latin_clips=sum(any('a'<=c<='z' for c in d['text_norm']) for d in train.values()),
    v4_ids=len(old),v4_v5_shared=len(old.keys()&train.keys()),val_ids=len(val),
    v5_val_shared_groups=len(groups(train)&groups(val)),outside_v4_v5=stats(ids),outside_known_groups=stats(fresh),
    previous_signal_thresholds=sum(q[k]['snr_db']>=35 and q[k]['active_frac']>=.4 and q[k]['dsil_frac']<=.1 and q[k]['dur']>=1 and 6<=q[k]['cps']<=20 for k in fresh))
print(json.dumps(result))
(base/'reports/v5_language_audit/indicvoices_inventory.json').write_text(json.dumps(result,indent=2))
