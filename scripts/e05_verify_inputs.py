from e05_train import records,dest,read,inspect,panel,root,hashlib,json
from e03_holdout import base
from e05_reserved import check
from collections import Counter,defaultdict
a,b=records('repeat'),records('diverse')
held,xs=check()
v,w,sel,test,other=panel()
groups={r['group'] for r in held}
valgroups={r['group'] for r in v}
assert not groups & valgroups
pool=list(read(root/'reports/original_pilot.jsonl'))
assert not groups & {r['group'] for r in pool+a+b}
assert not valgroups & {r['group'] for r in pool+a+b}
assert not {r['digest'] for r in held} & {r['digest'] for r in a+b}
assert all(all(x.get(k)==y.get(k) for k in ('language','step','source','fast','duration_bin','noise','snr')) for x,y in zip(a,b,strict=True))
assert all(x['text']==x['text_orig'] and x['raw_text'] for x in a+b)
for arm in (a,b):
 assert len(arm)==3072 and len({r['digest'] for r in arm}) in [384,3072]
 for i in range(0,len(arm),12):
  batch=arm[i:i+12]
  assert Counter(r['language'] for r in batch)=={'en':4,'hi':4,'hi-en':4}
  assert sum('noise' in r for r in batch)==3
 print(len({r['digest'] for r in arm}),len({r['group'] for r in arm}),sum(r['n'] for r in arm)/57600000)
by=defaultdict(dict)
for r in a+b:by[r['pcm_set']][r['id']]=r
matched=0
for key,d in by.items():
 for src in read(base/(key+'.jsonl')):
  r=d.pop(src['id'],None)
  if r:
   assert all(r[k]==src[k] for k in ('text','raw_text','offset','n'))
   matched+=1
 assert not d
print('matched source records',matched,flush=True)
for r in read(root/'data/manifests/model2_v5_train_manual_filtered.jsonl'):
 assert r['group'] not in groups
print('passed all checks')
