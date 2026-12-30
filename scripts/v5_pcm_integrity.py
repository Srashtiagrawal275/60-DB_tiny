"""Read-only V5 PCM integrity and cross-split exact duplicate audit."""
import json, hashlib, ast, re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
root=Path('D:/STT-60db-data/packed')
out=Path('reports/phase1')
def records(path):
    with path.open(encoding='utf8') as f:
        yield from map(json.loads,f)
def raw(d,default):
    key=d.get('pcm_set') or default
    if key not in maps:maps[key]=np.memmap(root/(key+'.pcm'),dtype='<i2',mode='r')
    a=d['offset']
    x=maps[key][a:a+d['n']]
    assert len(x)==d['n'] and len(x) and a>=0
    return x
def digest(x):
    return hashlib.blake2b(x,digest_size=16).hexdigest()
maps={}
pilot={d['id']:d['digest'] for d in records(Path('reports/model2_v5_pilot250/pilot.jsonl'))}
held=set()
splits=ast.literal_eval(re.search(r'EVAL_SETS = (\[.*?\])',Path('scripts/m2_cleanup_proposal.py').read_text(encoding='utf8'),re.S)[1])
for s in splits:
    for d in records(root/(s+'.jsonl')):held.add(digest(raw(d,s)))
with np.load('reports/model2_v5_averaged_qualification/dev_audio.npz') as a:
    for k in a.files:
        assert a[k].dtype==np.int16
        held.add(digest(a[k]))
print('held',len(held),flush=True)
counts=defaultdict(Counter); labels={};dups=set();conflicts=set()
manifest=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
items=sorted(records(manifest),key=lambda d:(d['pcm_set'],d['offset']))
for i,d in enumerate(items):
    x=raw(d,None);h=digest(x);c=counts[d['language']]
    c['rows']+=1
    c['held_matches']+=int(h in held)
    c['flat']+=int(x.min()==x.max())
    if d['id'] in pilot:
        assert h==pilot[d['id']]
        c['pilot_verified']+=1
    if h in labels:
        dups.add(h)
        if labels[h]!=d['text_norm']:conflicts.add(h)
    labels[h]=d['text_norm']
    if i%30000==0:print(i,flush=True)
result=dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),held_unique=len(held),unique=len(labels),duplicates=len(dups),conflicts=len(conflicts),languages=counts)
print(result)
(out/'pcm_integrity.json').write_text(json.dumps(result,indent=2))
