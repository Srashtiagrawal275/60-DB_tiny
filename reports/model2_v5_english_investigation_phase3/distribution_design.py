from pathlib import Path
import pandas as pd,numpy as np,json
p=Path(__file__).parent;q=p.parent/'model2_v5_english_investigation_phase2'
def records(f,keys):
 for line in open(f,encoding='utf8'):
  m=json.loads(line);yield tuple(m[k] for k in keys)
def frame(f,k):return pd.DataFrame.from_records(records(f,k.split()),columns=k.split())
df=frame('data/manifests/model2_v5_train_manual_filtered.jsonl','id language source n group text_norm')
a=frame(p.parent/'v5_audio.jsonl','id silence_pct rms_dbfs')
df=df.merge(a,on='id',validate='one_to_one')
r=pd.read_csv(q/'replay.csv')
assert len(df)==181520 and len(r)==12000
df['words']=df.text_norm.str.split().str.len();df['chars']=df.text_norm.str.len()
df['s']=df.n/16000;df['wps']=df.words/df.s
df['bin']=np.select([df.n<32000,df.n<64000,df.n<88000,df.n<=96000],[0,1,2,3],4)
df['pilot']=df.id.isin(r.id);assert df.pilot.sum()==12000
for k in ['language','source','n','group']:assert (df.set_index('id').loc[r.id,k].values==r[k].values).all()
out=[]
for (lang,src),g in df.groupby(['language','source']):
 t=g[g.pilot];n=len(t);budget=int(t.n.sum())
 # minimum change from uniform inclusion under count and audio budget, capped at 1
 x=g.s.values;lo=-20;hi=20
 for _ in range(50):
  mid=(lo+hi)/2;v=np.exp(mid*(x-x.mean()))
  wt=n*v/v.sum()
  if wt.max()>1:
   L=0;H=1/np.sort(v)[-n]
   for _ in range(60):
    y=(H+L)/2
    if np.minimum(1,v*y).sum()<n:L=y
    else:H=y
   wt=np.minimum(1,v*H)
  if wt@x<budget/16000:lo=mid
  else:hi=mid
 assert abs(wt@x-budget/16000)<.001
 counts=np.bincount(g.bin,weights=wt,minlength=5)
 b=np.floor(counts).astype(int);b[np.argsort(-(counts-b))[:n-b.sum()]]+=1
 assert b.sum()==n
 bmin=bmax=0
 for j,c in enumerate(b):
  vals=np.sort(g.n[g.bin==j].values)
  assert len(vals)>=c
  if c:bmin+=sum(vals[:c]);bmax+=sum(vals[-c:])
 out.append(dict(language=lang,source=src,full=len(g),eligible=sum(g.bin==3),control=n,audio_samples=budget,hours=budget/57600000,groups_full=g.group.nunique(),groups_eligible=g.group[g.bin==3].nunique(),groups_control=t.group.nunique(),speaker_cap=t.group.value_counts().max(),min_samples=bmin,max_samples=bmax,bracket=bmin<=budget<=bmax,**{'b'+str(i):c for i,c in enumerate(b)}))
o=pd.DataFrame(out);print(o[['language','source','control','bracket','b0','b1','b2','b3','b4']].to_string(index=False))
print(o.groupby('language')[['audio_samples','hours','b0','b1','b2','b3','b4']].sum())
o.to_csv(p/'quotas.csv',index=False,mode='x')
df['set']=np.select([df.pilot,df.s<4,df.bin==3],['pilot','under4','other_inband'],'rest')
res=[]
for tag,g in [('full',df),('pilot',df[df.pilot]),('under4',df[df.s<4]),('eligible',df[df.bin==3])]:
 for c in [['language'],['language','source']]:
  t=g.groupby(c).agg(n=('id','size'),groups=('group','nunique'),seconds=('s','mean'),words=('words','median'),chars=('chars','median'),wps=('wps','median'),quiet=('silence_pct','median'),rms=('rms_dbfs','median')).reset_index()
  t['stage']=tag;res.append(t)
z=pd.concat(res);z.to_csv(p/'manifest_contrast.csv',mode='x',index=False)
print(z[z.source.isna()].round(3).to_string(index=False))
print('unpadded per language',r.groupby('language').n.sum())
print('padded',r.groupby('micro').n.max().sum()*12)
