import json,collections,random
import numpy as np
from pathlib import Path
p=Path('reports/model2_v5_pilot250')
ids={d['id'] for d in map(json.loads,(p/'pilot.jsonl').open(encoding='utf8'))}
c=collections.Counter();full=collections.Counter()
for d in map(json.loads,open('data/manifests/model2_v5_train_manual_filtered.jsonl',encoding='utf8')):
 if d['language']=='en':
  full[d['source']]+=1
  if d['id'] in ids:c[d['source']]+=1
src={d['id']:d for d in map(json.loads,open('D:/STT-60db-data/packed/v1_cv27_india_dev.jsonl',encoding='utf8'))}
a=json.load(open(p.parent/'v5_readiness_india.json'));b=json.load(open(p/'v1_cv27_india_dev_final.json'))
def align(x,y):
 x=x.split();y=y.split()
 prev=[(i,0,0,i) for i in range(len(y)+1)]
 for i,w in enumerate(x):
  cur=[(i+1,0,i+1,0)]
  for j,v in enumerate(y):
   u,s,d,t=prev[j];z=(u+(w!=v),s+(w!=v),d,t)
   u,s,d,t=prev[j+1];r=(u+1,s,d+1,t)
   u,s,d,t=cur[-1];l=(u+1,s,d,t+1)
   cur.append(min([z,r,l],key=lambda el:el[0]))
  prev=cur
 return np.array(prev[-1])
g=collections.defaultdict(lambda:np.zeros(2,dtype=int));bands=collections.defaultdict(lambda:np.zeros(5,dtype=int))
tot=np.zeros((2,4),dtype=int);examples=[]
for d,e in zip(a,b):
 assert d['id']==e['id'] and d['ref']==e['ref']
 it=src[d['id']];x,y=[align(d['ref'],z['hyp']) for z in (d,e)]
 tot+=[x,y];n=len(d['ref'].split())
 g[it['group']]+=[int(y[0]-x[0]),n]
 band='below' if it['n']<88000 else 'above' if it['n']>96000 else 'inside'
 bands[band]+=[1,n,x[0],y[0],y[0]-x[0]]
 examples.append((int(y[0]-x[0]),d['id'],d['ref'],d['hyp'],e['hyp']))
arr=np.stack(list(g.values()));rng=np.random.default_rng(36200)
s=arr[rng.integers(len(arr),size=(10000,len(arr)))].sum(1)
res=dict(pilot_en=c,manifest_en=full,edits_total_sub_del_ins=tot.tolist(),speakers=len(g),worse_groups=int((arr[:,0]>0).sum()),better_groups=int((arr[:,0]<0).sum()),speaker_bootstrap_95pp=np.percentile(100*s[:,0]/s[:,1],[2.5,97.5]).tolist(),by_duration={k:v.tolist() for k,v in bands.items()},worst_group_delta=int(arr[:,0].max()))
print(res)
res['largest_changes']=sorted(examples,reverse=True)[:8]
print(res['largest_changes'][:3])
(p/'india_diagnostic.json').write_text(json.dumps(res,indent=2))
