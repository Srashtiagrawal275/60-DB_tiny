import pandas as pd,numpy as np,json,itertools
from pathlib import Path
from src.evaluation.metrics import edit_distance
p=Path(__file__).parent
a=pd.read_csv(p/'acoustic_inspection.csv',keep_default_na=False)
e=pd.read_csv(p/'emission_comparison.csv');w=pd.read_csv(p/'word_edits.csv')
d=pd.read_csv(p/'panel.csv').set_index('id');cc=json.load(open(p/'energy.json'))
rng=np.random.default_rng(36450)
diag=[];res=[]
for row in a.itertuples():
 k=row.id;ref=row.ref.replace(' ','');r=dict(id=k,short=row.short,speaker=row.speaker,chars=len(ref),n=1)
 for u,h in [('36200',row.baseline),('36450',row.pilot)]:
  r['edit'+u]=edit_distance(ref,h.replace(' ',''))
  r['tokens'+u]=len(h);r['space'+u]=h.count(' ')
 r['letters']=r['edit36450']-r['edit36200']
 r['space']=r['space36450']-r['space36200']
 r['onlyspace']=int(row.baseline!=row.pilot and row.baseline.replace(' ','')==row.pilot.replace(' ',''))
 r['moreD']=row.D_delta>0
 for lag in [-.4,-.2,0,.2,.4]:
  for tag in ['near','low','outside']:r[tag+str(lag)]=0
  for u,sign in [('36200',-1),('36450',1)]:
   for f,c in json.loads(getattr(row,'trace_'+u)):
    j=int(np.floor((f+.5)*len(cc[k]['packed_db'])/e.loc[(e.id==k)&(e['update']==int(u)),'encoder'].iloc[0]+lag*100))
    if j<0 or j>=len(cc[k]['packed_db']):r['outside'+str(lag)]+=sign;continue
    if cc[k]['packed_db'][j]<d.threshold_db[k]:r['low'+str(lag)]+=sign
    if any(i-10<=j<l+10 for i,l in cc[k]['gaps']):r['near'+str(lag)]+=sign
 diag.append(r)
z=pd.DataFrame(diag);z.to_csv(p/'sensitivity.csv',index=False,mode='x')
for short,g in z.groupby('short'):
 print(short,g.sum(numeric_only=True).to_dict())
 t=g.groupby('speaker')[['letters','chars']].sum().values
 b=rng.multinomial(len(t),[1/len(t)]*len(t),size=10000)@t
 print(100*g.letters.sum()/g.chars.sum(),np.percentile(100*b[:,0]/b[:,1],[2.5,97.5]))
 print(g[g.moreD].agg({'n':'sum','space':'sum','letters':'sum','onlyspace':'sum'}),sum(g.moreD&(g.space<0)))
print(e.groupby(['short','update'])[['max_per_frame','burst_max']].max())
print(a[a.new_exact_join!=''][['id','new_exact_join','D_delta']].to_string(index=False))
print(w[w.short&w.newD].groupby('function').stable.sum())
