from pathlib import Path
import json,numpy as np,pandas as pd,sys
from src.evaluation.metrics import edit_distance
p=Path(__file__).parent
root=p.parent
q=root/'model2_v5_pilot250'
def load(f):return json.loads(f.read_text(encoding='utf8'))
def align(a,b):
 prev=[(j,0,0,j) for j in range(len(b)+1)]
 for i,x in enumerate(a,1):
  r=[(i,0,i,0)]
  for j,y in enumerate(b,1):
   z=prev[j-1];d=prev[j];v=r[-1]
   r.append(z if x==y else min((z[0]+1,z[1]+1,z[2],z[3]),(d[0]+1,d[1],d[2]+1,d[3]),(v[0]+1,v[1],v[2],v[3]+1),key=lambda a:a[0]))
  prev=r
 return prev[-1]
data=[];est=[];ci=[]
rng=np.random.default_rng(36200)
pct=[0,25,50,75,100]
archive=load(q/'evaluation.json')
for name,suffix in [('v1_cv27_india_dev','india'),('v1_val','val')]:
 if suffix=='val' and 'early' in sys.argv:break
 meta={d['id']:d for d in map(json.loads,open('D:/STT-60db-data/packed/'+name+'.jsonl',encoding='utf8'))}
 for w in pct:
  f=root/('v5_readiness_'+suffix+'.json') if w==0 else q/(name+'_final.json') if w==100 else p/(name+'_'+str(w)+'.json')
  rows=load(f)
  assert len(rows)==len(meta)==len({r['id'] for r in rows})
  for r in rows:
   m=meta[r['id']];a=r['ref'];h=r['hyp'];assert a==m['text']
   e,s,d,i=align(a.split(),h.split())
   data.append(dict(id=r['id'],pilot_pct=w,lang='india' if suffix=='india' else r['lang'],group=m['group'],seconds=m['n']/16000,chars=len(a.strip()),words=len(a.split()),edits=e,S=s,D=d,I=i,C=edit_distance(a.strip(),h.strip()),tokens=len(h),spaces=h.count(' '),empty=int(not h.strip())))
df=pd.DataFrame(data)
india=df.lang=='india'
sets={'Indian English':india,'India <4s':india&(df.seconds<4),'India >=4s':india&(df.seconds>=4)}
if 'early' not in sys.argv:sets.update({'Hindi':df.lang=='hi','Hinglish':df.lang=='hi-en','Target pooled':df.lang!='en','Peoples Speech':df.lang=='en','v1_val':~india})
for name,mask in sets.items():
 g=df[mask];cols=['words','chars','edits','S','D','I','C','tokens','spaces','empty','seconds']
 t=g.groupby('pilot_pct')[cols].sum()
 for w in pct:
  r=t.loc[w]
  W=100*r.edits/r.words;C=100*r.C/r.chars
  if w in (0,100) and name in archive['baseline']:
   chk=archive['baseline' if w==0 else 'final'][name]['strict']
   assert abs(chk['cer']-C)<1e-7 and abs(chk['wer']-W)<1e-7
  est.append(dict(split=name,pilot_pct=w,n=len(g)//5,WER=W,CER=C,tps=r.tokens/r.seconds,**r.to_dict()))
 if name in ['Indian English','India <4s','India >=4s','Hindi','Hinglish']:
  x=g.groupby(['group','pilot_pct'])[['words','chars','edits','C']].sum().unstack().values
  G=len(x);v=np.vstack([rng.multinomial(G,[1/G]*G,size=250)@x for _ in range(40)])
  for metric,j in [('WER',0),('CER',5)]:
   rates=100*v[:,10+j:15+j]/v[:,j:j+5]
   for k in [1,2,3]:
    for u in [0,4]:
     diff=rates[:,k]-rates[:,u]
     lo,hi=np.percentile(diff,[2.5,97.5])
     ci.append(dict(split=name,metric=metric,groups=G,pilot_pct=pct[k],vs=pct[u],lo=lo,hi=hi))
z=pd.DataFrame(est)
print(z[['split','pilot_pct','WER','CER','S','D','I','tokens','spaces']].round(3).to_string(index=False))
if 'early' not in sys.argv:
 for name,table in [('scores',z),('paired',df),('uncertainty',pd.DataFrame(ci))]:table.to_csv(p/(name+'.csv'),index=False,mode='x')
