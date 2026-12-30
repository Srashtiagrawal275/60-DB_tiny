from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).parent
w=pd.read_csv(p/'word_edits.csv',keep_default_na=False)
g=w[w.short].copy();g['length']=g.word.str.len();g['small']=g.length<=3
print(g.groupby(['function','small']).agg(n=('id','size'),ed=('delta','sum'),alt=('alt_delta','sum')))
print(g.groupby('word').delta.agg(['size','sum']).sort_values('sum',ascending=False).head(10))
a=pd.read_csv(p/'acoustic_inspection.csv')
e=pd.read_csv(p/'emission_comparison.csv')
for flag in [True,False]:
 h=a[a.short==flag]
 print(flag,h[h.D_delta>0].D_delta.sum(),h[h.D_delta<0].D_delta.sum())
 print(h.groupby('activity').agg(n=('id','size'),words=('ref',lambda s:s.str.split().str.len().sum()),ed=('errors_delta','sum'),D=('D_delta','sum')))
r=np.random.default_rng(42)
rows=[]
for short,h in e.groupby('short'):
 for c in ['start_tokens','middle_tokens','end_tokens','near_pause_tokens','quiet_tokens','first','tail','blank_only','consecutive_pairs','length_ratio']:
  x=h.pivot(index='id',columns='update',values=c)
  t=(x[36450]-x[36200]).groupby(a.set_index('id').speaker).agg(['sum','size']).values
  b=r.multinomial(len(t),[1/len(t)]*len(t),size=10000)@t
  lo,hi=np.percentile(b[:,0]/b[:,1],[2.5,97.5])
  rows.append(dict(short=short,n=len(x),speakers=len(t),measure=c,mean=t[:,0].sum()/len(x),low=lo,high=hi))
z=pd.DataFrame(rows);z.to_csv(p/'timing_uncertainty.csv',mode='x',index=False)
print(z[z.short].round(3).to_string(index=False))
