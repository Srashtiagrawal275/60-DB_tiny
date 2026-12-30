import csv,json,numpy as np,re
from pathlib import Path
from collections import Counter
from src.evaluation.metrics import edit_distance,wer,cer
p=Path(__file__).parent
meta={d['id']:d for d in map(json.loads,open('D:/STT-60db-data/packed/v1_cv27_india_dev.jsonl',encoding='utf8'))}
def align(r,h):
 a=[(j,0,0,j) for j in range(len(h)+1)]
 for i,x in enumerate(r,1):
  b=[(i,0,i,0)]
  for j,y in enumerate(h,1):
   def add(t,k):return (t[0]+1,*(t[l]+(l==k) for l in range(1,4)))
   b.append(a[j-1] if x==y else min(add(a[j-1],1),add(a[j],2),add(b[-1],3),key=lambda t:t[0]))
  a=b
 assert a[-1][0]==edit_distance(r,h)
 return a[-1]
rows=[]
for a,b in zip(*(json.loads((p/f'{u}.json').read_text()) for u in (36200,36450)),strict=True):
 m=meta[a['id']];r=a['ref']
 assert r==b['ref']==m['text'] and a['id']==b['id']
 d=dict(id=a['id'],speaker=m['group'],source=m['source'],seconds=m['n']/16000,ref=r,words=len(r.split()),chars=len(r.strip()))
 for k,h in [('36200',a['hyp']),('36450',b['hyp'])]:
  d[k]=h
  for t,v in zip(['errors','S','D','I'],align(r.split(),h.split())):d[t+k]=v
  d['C'+k]=edit_distance(r.strip(),h.strip())
  d['dev'+k]=int(bool(re.search('[\u0900-\u097f]',h)))
  d['WER'+k]=100*wer(r,h);d['CER'+k]=100*cer(r,h)
 for t in ['errors','S','D','I','C','WER','CER']:d[t+'_delta']=d[t+'36450']-d[t+'36200']
 z=d['errors_delta'];d['category']='improved' if z<0 else 'regressed' if z else 'unchanged'
 rows.append(d)
with open(p/'clip_comparison.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def stats(g):
 return [len(g)]+[sum(d[k] for d in g) for k in 'words chars errors36200 errors36450 S_delta D_delta I_delta C_delta dev36200 dev36450'.split()]
print(stats(rows),Counter(d['category'] for d in rows))
for k in ['36200','36450']:print(k,[sum(d[t+k] for d in rows) for t in ['S','D','I','C']])
for key in [lambda d:d['category'],lambda d:d['words']>10,lambda d:(d['dev36200'],d['dev36450']),lambda d:1 if 5.5<=d['seconds']<=6 else 0]:
 for v in set(map(key,rows)):print(v,stats([d for d in rows if key(d)==v]))
groups=sorted(set(d['speaker'] for d in rows))
g=[stats([d for d in rows if d['speaker']==v]) for v in groups]
print(len(g),sorted(g,key=lambda a:a[4]-a[3])[-3:])
for mat in [g,[stats([d]) for d in rows]]:
 x=np.array(mat)[:,[1,3,4]]
 y=x[np.random.default_rng(42).integers(len(x),size=(10000,len(x)))].sum(1)
 print(np.percentile(100*(y[:,2]-y[:,1])/y[:,0],[2.5,97.5]))
print(Counter(d['id'].split(':')[0] for d in map(json.loads,open(p.parent/'model2_v5_pilot250/pilot.jsonl',encoding='utf8'))))
