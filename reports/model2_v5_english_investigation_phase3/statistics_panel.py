from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).parent;q=p.parent/'model2_v5_english_investigation_phase2'
d=pd.read_csv(p/'panel.csv')
z=pd.read_csv(q/'paired.csv')
for c in z:
 if c not in d:d[c]=d.id.map(z.set_index('id')[c])
d['under4']=(d.seconds<4).astype(int)
d['ds']=np.floor(d.seconds*2)
d['tok_delta']=d.tokens36450-d.tokens36200
d['sp_delta']=d.spaces36450-d.spaces36200
d['nonsp_delta']=d.tok_delta-d.sp_delta
rng=np.random.default_rng(36200);out=[]
def store(typ,term,k,n,G,b,lo,hi,detail=''):
 out.append(dict(method=typ,contrast=term,metric=k,n=n,speakers=G,estimate=b,lo=lo,hi=hi,detail=detail))
def boot(g,name):
 x=g.assign(n=1).groupby('speaker')[['errors_delta','C_delta','D_delta','S_delta','I_delta','tok_delta','sp_delta','nonsp_delta','words','chars','n']].sum().values
 G=len(x)
 a=np.vstack([x.sum(0),rng.multinomial(G,[1/G]*G,size=10000)@x])
 for j,k in enumerate(['WER','CER','D','S','I','tokens','spaces','nonspace']):
  vals=a[:,j]/a[:,9 if j==1 else 8 if j<5 else 10]*(100 if j<5 else 1)
  store('paired',name,k,len(g),G,vals[0],*(np.percentile(vals[1:],[2.5,97.5]) if G>1 else [None,None]))
for name,g in [('all',d),('core',d[d.core])]:
 for short,s in g.groupby('under4'):boot(s,name+str(short))
for c in ['activity','duration_bin','word_bin']:
 for v,g in d.groupby(c):boot(g,c+' '+v)
for sub,g in [('all',d),('core',d[d.core]),('2plus',d[d.seconds>=2])]:
 for spec in ['seconds words ratio pauses mean_pause_s','seconds words active','seconds words ratio under4','seconds words ratio chars wps','seconds words silence_s','seconds words ratio']:
  names=spec.split()
  x=np.column_stack([g[names].values,pd.get_dummies(g.speaker).values]).astype(float)
  for k,yname in [('WER','errors'),('CER','C'),('D','D'),('tokens','tok'),('spaces','sp')]:
   w=g.chars.values if k=='CER' else g.words.values if k in ['WER','D'] else np.ones(len(g))
   y=g[yname+'_delta'].values/w*(100 if k in ['WER','CER','D'] else 1)
   A=np.linalg.pinv(x.T@(w[:,None]*x));beta=A@(x.T@(w*y))
   sc=pd.DataFrame(x*(w*(y-x@beta))[:,None]).groupby(g.speaker.values).sum().values
   G=len(sc);n,m=x.shape
   se=np.sqrt(np.diag(A@sc.T@sc@A)*G/(G-1)*(n-1)/(n-m))
   for j,v in enumerate(names):store('FE_'+sub,v,k,n,G,beta[j],beta[j]-2.03*se[j],beta[j]+2.03*se[j],spec)
# disjoint same-speaker pairs, sort on nuisance mismatch, deterministic ties
for term in ['seconds','words','ratio']:
 for same in [True,False]:
  pairs=[]
  for i in range(len(d)):
   for j in range(i):
    if same and d.speaker[i]!=d.speaker[j]:continue
    s=abs(d.seconds[i]-d.seconds[j]);w=abs(d.words[i]-d.words[j]);r=abs(d.ratio[i]-d.ratio[j])
    if term=='seconds' and w==0 and s>=1 and r<=.15:cost=r
    elif term=='words' and s<=.25 and w>=2 and r<=.15:cost=s+r
    elif term=='ratio' and s<=.5 and w==0 and r>=.15:cost=s
    else:continue
    pairs.append((cost,i,j))
  seen=set();hi=[];lo=[]
  for cost,i,j in sorted(pairs):
   if i in seen or j in seen:continue
   seen.update([i,j])
   if d[term][i]<d[term][j]:i,j=j,i
   hi.append(i);lo.append(j)
  if not hi:continue
  for k in ['WER','CER','D']:
   y=d[k+'_delta'] if k!='D' else 100*d.D_delta/d.words
   delta=y.iloc[hi].values-y.iloc[lo].values
   M=len(hi)
   if same:
    a=pd.DataFrame(dict(v=delta,n=1)).groupby(d.speaker.iloc[hi].values).sum().values;G=len(a)
    t=rng.multinomial(G,[1/G]*G,size=10000)@a;b=t[:,0]/t[:,1]
   else:b=delta[rng.integers(M,size=(10000,M))].mean(1)
   store('same_speaker' if same else 'matched',term,k,2*M,d.speaker.iloc[list(seen)].nunique(),delta.mean(),*np.percentile(b,[2.5,97.5]),str(M)+' pairs, mean gap '+str(np.mean(d[term].iloc[hi].values-d[term].iloc[lo].values)))
w=pd.read_csv(p/'word_edits.csv')
for flag,g in w.groupby('short'):
 for key in ['delta','alt_delta']:
  t=g.groupby(['speaker','function'])[key].agg(['sum','size']).unstack(fill_value=0).values
  G=len(t);a=np.vstack([t.sum(0),rng.multinomial(G,[1/G]*G,size=10000)@t])
  v=100*(a[:,1]/a[:,3]-a[:,0]/a[:,2])
  store('function_minus_other',str(flag),key,g.id.nunique(),G,v[0],*np.percentile(v[1:],[2.5,97.5]),str(len(g))+' words')
o=pd.DataFrame(out);o.to_csv(p/'duration_activity_analysis.csv',index=False,mode='x')
print(o[((o.method=='paired')&o.contrast.isin(['core1','core0','all1']))|((o.method=='FE_all')&(o.detail=='seconds words ratio pauses mean_pause_s')&(o.contrast=='seconds'))|o.method.isin(['same_speaker','matched','function_minus_other'])].round(3).to_string(index=False))
