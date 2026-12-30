"""Build only. No training or production writes."""
from pathlib import Path
from collections import defaultdict,Counter
from random import Random
import hashlib,json
d=Path(__file__).resolve().parent
b=(d.parent/'E05/diverse.jsonl').read_bytes()
assert hashlib.sha256(b).hexdigest()=='0965b526fc9d84d657afc5a8c1dc97451f2591ff5cdbc0e7274481b124a0cb86'
rows=list(map(json.loads,b.splitlines()))
assert len(rows)==len({r['id'] for r in rows})==3072
rng=Random(7302)
updates=[]
for l in ['en','hi','hi-en']:
    cells=defaultdict(list)
    for i,r in enumerate(rows):
        assert r['text']==r['text_orig']
        if r['language']==l and r.get('noise') not in (None,'speech'):
            cells[r['noise'],r['snr']].append(i)
    n=sum(map(len,cells.values()));assert n==205
    q={k:77*len(v)//n for k,v in cells.items()}
    for k in sorted(q,key=lambda k:(-(77*len(cells[k])%n),k))[:77-sum(q.values())]:q[k]+=1
    for k in sorted(q):
        for i in rng.sample(cells[k],q[k]):
            updates.append(dict(index=i,id=rows[i]['id'],before=k[0],snr=k[1],language=l))
            rows[i]['noise']='speech'
    c=Counter(r.get('noise') for r in rows if r['language']==l)
    assert c[None]==768 and c['speech']==128 and sum(c.values())==1024
    print(l,c)
assert len(updates)==231
for old,r in zip(map(json.loads,b.splitlines()),rows):
    assert {k for k in old.keys()|r.keys() if old.get(k)!=r.get(k)}<={'noise'}
for name,seq in [('candidate',rows),('changes',updates)]:
    with (d/(name+'.jsonl')).open('x',encoding='utf8') as f:
        for r in seq:print(json.dumps(r,ensure_ascii=False),file=f)
