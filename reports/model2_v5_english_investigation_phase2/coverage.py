from pathlib import Path
import json,pandas as pd,numpy as np
p=Path(__file__).parent
r=pd.read_csv(p/'replay.csv')
a=pd.DataFrame(map(json.loads,open(p.parent/'v5_audio.jsonl',encoding='utf8')))
g=r.merge(a,on=['id','digest'],validate='one_to_one')
assert len(g)==12000
g=g.groupby(['language','source']).agg(n=('id','size'),rate=('sample_rate','median'),channels=('channels','median'),rms=('rms_dbfs','median'),silence=('silence_pct','median'),rail=('rail_pct',lambda x:sum(x>0)),peak=('peak','median'))
g.to_csv(p/'recording.csv',mode='x');print(g.loc['en'])
d=pd.read_csv(p/'paired.csv')
d['under4']=d.seconds<4;d['short5']=d.words<=5
d['distance']=np.maximum(0,np.maximum(5.5-d.seconds,d.seconds-6))
d['lostspaces']=d.spaces36450-d.spaces36200
d['losttokens']=d.tokens36450-d.tokens36200
d['actQ']=pd.qcut(d.active,4)
print(d.groupby('actQ',observed=True).agg(n=('id','size'),words=('words','sum'),seconds=('seconds','mean'),ed=('errors_delta','sum'),D=('D_delta','sum'),tokens=('losttokens','sum')))
print(d.groupby(['under4','short5']).agg(n=('id','size'),words=('words','sum'),ed=('errors_delta','sum'),D=('D_delta','sum'),tokens=('losttokens','sum')))
print(d.groupby('under4')[['first36200','first36450','tail36200','tail36450','tps36200','tps36450','blank_share36200','blank_share36450','burst336200','burst336450']].mean().T)
print(pd.crosstab(d.under4,np.sign(d.lostspaces)))
print(d.dtypes['raw_sr'],d.raw_sr.value_counts(),d.raw_seconds.sub(d.seconds).describe())
out=[]
for names in [['seconds','words','active','snr'],['seconds','words','active','under4'],['seconds','words','active','short5'],['seconds','words','active','distance']]:
 x=np.column_stack([d[names].values,pd.get_dummies(d.speaker).values]).astype(float)
 for k in ['errors','C','D','I','S','lostspaces','losttokens']:
  w=(d.chars if k=='C' else d.words).values if not k.startswith('lost') else np.ones(len(d))
  y=d[k+'_delta'].values/w*100 if not k.startswith('lost') else d[k].values
  A=np.linalg.pinv(x.T@(w[:,None]*x));beta=A@(x.T@(w*y))
  score=pd.DataFrame(x*(w*(y-x@beta))[:,None]).groupby(d.speaker).sum().values
  se=np.sqrt(np.diag(A@score.T@score@A)*39/38*399/(400-x.shape[1]))
  for j,v in enumerate(names):out.append(dict(model=names[-1],metric=k,term=v,beta=beta[j],low=beta[j]-2.03*se[j],high=beta[j]+2.03*se[j]))
o=pd.DataFrame(out);o.to_csv(p/'activity.csv',mode='x',index=False)
print(o[((o.model=='snr')&o.term.isin(['active','seconds']))|((o.term==o.model)&o.metric.isin(['errors','D','C']))].round(3).to_string(index=False))
