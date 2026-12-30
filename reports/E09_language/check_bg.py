from replay import D,B,root,json,hashlib
def rows(p):
    with p.open(encoding="utf8") as f:yield from map(json.loads,f)
pool=list(rows(D.parent/'original_pilot.jsonl'))
used=set()
arms=[list(rows(D.parent/'E05'/n)) for n in ['repeat.jsonl','diverse.jsonl']]
for i,r in enumerate(rows(D/'candidate.jsonl')):
    if r.get('noise')!='speech':continue
    n=r['step']*12+i%12
    blocked={a[i]['group'] for a in arms}
    bg=[(n+j)%len(pool) for j in range(12) if pool[(n+j)%len(pool)]['group'] not in blocked][:4]
    assert len(bg)==4
    used.update(bg)
ids={pool[i]['id'] for i in used}
groups={pool[i]['group'] for i in used}
tr={r['id'] for r in rows(root/'data/manifests/model2_v5_train_manual_filtered.jsonl')}
print(len(ids),len(ids-tr),len(groups))
for p in [B/'panel.jsonl',D.parent/'E05/reserved.jsonl',root/'experiments/v5/v5_dev_vaani.jsonl']:
    overlap=groups & {r['group'] for r in rows(p)}
    print(p.name,len(overlap))
print('candidate sha256',hashlib.sha256((D/'candidate.jsonl').read_bytes()).hexdigest())
