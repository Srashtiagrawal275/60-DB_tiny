import json,random,hashlib,pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).parent
q=p.parent/'model2_v5_pilot250'
def read(path):return [json.loads(x) for x in open(path,encoding='utf8')]
def save(df,name):df.to_csv(p/(name+'.csv'),mode='x',index=False)
pre=json.load(open(q/'preflight.json'))
def check(path,h):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==h
 return read(path)
a=check(q/'pilot.jsonl',pre['pilot_sha256'])
full=check(Path('data/manifests/model2_v5_train_manual_filtered.jsonl'),pre['config']['manifest']['sha256'])
logs=read(q/'kaggle/pilot.jsonl')
steps=[d for d in logs if 'pilot_step' in d]
rng=random.Random(36200)
pools=[[d for d in full if d['language']==l and 88000<=d['n']<=96000] for l in ('hi','hi-en','en')]
for g in pools:rng.shuffle(g)
sel=[g[i] for i in range(4000) for g in pools]
assert all(all(x[k]==y[k] for k in ('id','language','n','text_norm','text_orig')) for x,y in zip(sel,a,strict=True))
assert len(steps)==250 and sum(d['n'] for d in a)==logs[-1]['samples']
for i,r in enumerate(steps):
 assert (r['update'],r['first_index'],r['last_index'])==(36201+i,i*48,i*48+47)
 assert abs(sum(d['n'] for d in a[i*48:i*48+48])/16000-r['seconds'])<.001
print('digests',len(set(d['digest'] for d in a)), 'lr',steps[0]['lr'],steps[-1]['lr'],sum(d['nonfinite'] for d in steps))
df=pd.DataFrame(full)
df['seconds']=df.n/16000
df['words']=df.text_norm.str.split().str.len()
df['wps']=df.words/df.seconds
df['frames']=(df.n-400)//160+1
df['changed']=df.text_orig!=df.text_norm
df['raw_change']=df.raw_text!=df.text_norm
df['eligible']=df.n.between(88000,96000)
df['bucket']=np.select([df.n<32000,df.n<64000,df.n<88000,df.n<=96000],['lt2','2to4','4to5.5','5.5to6'],'gt6')
pilot=df.set_index('id',drop=False).loc[[d['id'] for d in a]].copy()
pilot['update']=36201+np.arange(len(a))//48
pilot['micro']=np.arange(len(a))//12
pilot['digest']=[d['digest'] for d in a]
assert pilot.groupby(['micro','language']).size().eq(4).all()
save(pilot[['update','micro','id','source','language','group','n','seconds','frames','words','wps','digest','changed','sr_in','bucket']],'replay')
save(pilot.groupby(['update','language','source']).agg(clips=('n','size'),seconds=('seconds','sum'),words=('words','sum')).reset_index(),'updates')
def summary(g):
 d=dict(clips=len(g),unique=g.id.nunique(),hours=g.seconds.sum()/3600,groups=g.group.nunique(),missing_group=g.group.isna().sum(),largest_group=g.group.value_counts().max(),words=g.words.sum(),normalized=g.changed.sum(),raw_diff=g.raw_change.sum(),rates=str(g.sr_in.value_counts(dropna=False).to_dict()),eligible=g.eligible.sum(),unique_text=g.text_norm.nunique())
 for k in ['lt2','2to4','4to5.5','5.5to6','gt6']:d[k]=(g.bucket==k).sum()
 for k in ['seconds','words','wps','frames']:
  for t in [0,10,50,90,100]:d[k+str(t)]=g[k].quantile(t/100)
 return d
rows=[]
for stage,f in [('manifest',df),('eligible',df[df.eligible]),('pilot',pilot)]:
 for keys in [['language'],['source'],['language','source']]:
  for k,g in f.groupby(keys):
   rows.append(dict(stage=stage,**dict(zip(keys,k if isinstance(k,tuple) else (k,))),**summary(g)))
s=pd.DataFrame(rows)
print(s[(s.language=='en')|((s.stage=='pilot')&s.source.isna())][['stage','language','source','clips','hours','groups','eligible','normalized','words']].to_string(index=False))
print(pilot.groupby('source').group.apply(lambda x:x.str.split(':').str[0].value_counts().head(1).index[0][:28]))
save(s,'distribution')
v=read('D:/STT-60db-data/packed/v1_cv27_india_dev.jsonl')
qual={'en_cv27:'+d['path']:d for d in read('data/cv27_india_v2_quality.jsonl')}
for label,f in [('full',df),('eligible',df[df.eligible]),('pilot',pilot),('dev',pd.DataFrame(v))]:
 g=f[f.source=='en_cv27_india']
 z=pd.DataFrame([qual[i] for i in g.id if i in qual])
 print(label,len(g),len(z),g.group.nunique(),g.group.isin([d['group'] for d in v]).sum(),z.snr_db.median(),(z.clip_frac>0).sum(),(z.starts_mid_speech=='yes').sum(),(z.ends_mid_speech=='yes').sum())
print('overlaps',pilot.id.isin([d['id'] for d in v]).sum(),pilot.group.isin([d['group'] for d in v]).sum())
