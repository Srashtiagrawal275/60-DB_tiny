import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).parent
d=pd.read_csv(p/'paired.csv')
assert len(d)==400 and d.id.nunique()==400 and d.D36200.sum()==254
for k in ['tokens','silent','multi','burst3','first','tail','spaces','token_spaceDel','token_spaceIns','token_Drun','token_Irun','tps','tpw','blank_share','early','repeat','short']:
 d[k+'_delta']=d[k+'36450']-d[k+'36200']
d['short4']=(d.seconds<4).astype(int);d['short5']=(d.words<=5).astype(int)
d['short10']=(d.words<=10).astype(int)
d['distance']=np.maximum(0,np.maximum(5.5-d.seconds,d.seconds-6))
d['wden']=d.words/d.frames
d['rawW']=100*d.errors_delta/d.words
d['rawC']=100*d.C_delta/d.chars
cols=['errors','C','S','D','I','tokens','silent','multi','burst3','first','tail','spaces','token_spaceDel','token_spaceIns','token_Drun','token_Irun','tps','tpw','blank_share','early','repeat','short']
rng=np.random.default_rng(36200)
def ratios(z):
 x=z[:,:len(cols)].copy()
 x[:,[0,2,3,4]]*=100/z[:,[-3]]
 x[:,1]*=100/z[:,-2]
 x[:,5:]/=z[:,[-1]]
 return x
boot=[]
for subset,g in [('all',d),('under4',d[d.seconds<4]),('4plus',d[d.seconds>=4]),('2to4',d[d.bucket=='2to4']),('5orless',d[d.words<=5])]:
 a=g[[k+'_delta' for k in cols]+['words','chars']].copy();a['n']=1
 for unit,t in [('clip',a),('speaker',a.groupby(g.speaker).sum())]:
  z=t.to_numpy(float);m=len(z)
  b=np.vstack([ratios(rng.multinomial(m,[1/m]*m,size=500)@z) for _ in range(40)])
  for k,est,lo,hi in zip(cols,ratios(z.sum(0,keepdims=True))[0],*np.percentile(b,[2.5,97.5],axis=0)):
   boot.append(dict(subset=subset,unit=unit,n=len(g),clusters=m,metric=k,estimate=est,lo=lo,hi=hi))
b=pd.DataFrame(boot);b.to_csv(p/'bootstrap.csv',index=False,mode='x')
print(b[((b.subset=='all')&((b.unit=='speaker')|b.metric.isin(cols[:5])))|((b.unit=='speaker')&b.subset.isin(['under4','4plus'])&b.metric.isin(cols[:6]))].round(4).to_string(index=False))
out=[]
for subset,g in [('all',d),('exclude_lt2',d[d.seconds>=2])]:
 for spec in ['seconds words','seconds words short4','seconds words short5','seconds words short10','seconds words wps','seconds words distance']:
  for fe in [False,True]:
   names=spec.split()
   x=np.column_stack([np.ones(len(g)),g[names].values])
   if fe:x=np.column_stack([x,pd.get_dummies(g.speaker,drop_first=True).values.astype(float)])
   for k in cols[:6]+['tps']:
    denom=g.chars if k=='C' else g.words
    w=denom.values if k in cols[:5] else np.ones(len(g))
    y=g[k+'_delta'].values/w*(100 if k in cols[:5] else 1)
    A=np.linalg.pinv(x.T@(w[:,None]*x))
    beta=A@(x.T@(w*y))
    score=pd.DataFrame(x*(w*(y-x@beta))[:,None]).groupby(g.speaker.values).sum().values
    n,m=x.shape;G=len(score)
    se=np.sqrt(np.diag(A@score.T@score@A)*G/(G-1)*(n-1)/(n-m))
    for j,v in enumerate(names,1):out.append(dict(subset=subset,n=n,speakers=G,speaker_FE=fe,spec=spec,metric=k,term=v,beta=beta[j],low=beta[j]-2.03*se[j],high=beta[j]+2.03*se[j]))
o=pd.DataFrame(out);o.to_csv(p/'controls.csv',mode='x',index=False)
print(o[(o.subset=='all')&o.speaker_FE&((o.spec=='seconds words')|(o.term.str.startswith('short')))&o.metric.isin(['errors','C','D'])].round(3).to_string(index=False))
c=d[['seconds','raw_seconds','frames','encoder','words','wps','wden','cpf','distance','snr','active','rawW','rawC']].corr()[['rawW','rawC']]
print(c.round(3));c.to_csv(p/'correlations.csv',mode='x')
for k in ['rawW','rawC']:
 y=d[k].values;ix=pd.factorize(d.speaker)[0];counts=np.bincount(ix)
 def eta(y):return np.sum(np.bincount(ix,y-y.mean())**2/counts)/np.sum((y-y.mean())**2)
 v=eta(y);print(k,v,(1+sum(eta(rng.permutation(y))>=v for i in range(10000)))/10001)
for name,g in d.groupby('short4'):
 print(name,len(g),g[['words','chars','errors_delta','C_delta','tokens36200','tokens36450','spaces36200','spaces36450','encoder','silent36200','silent36450','seconds','token_spaceDel36200','token_spaceDel36450']].sum().to_dict())

