import pandas as pd,json,numpy as np
from pathlib import Path
p=Path(__file__).parent;q=p.parent/'model2_v5_english_investigation_phase2'
a=pd.read_csv(p/'acoustic_inspection.csv',keep_default_na=False)
tok=json.load(open('tokenizers/cp_test4_v1.json',encoding='utf8'))['itos']
x,y=[json.load(open(q/f'trace{u}.json')) for u in [36200,36450]]
out=[]
for r in a.itertuples():
 A=x[r.id]['events'];B=y[r.id]['events']
 row=dict(id=r.id,short=r.short,speaker=r.speaker,moreD=r.D_delta>0,category=r.category,first='same',same_next=False)
 for j,(a1,b1) in enumerate(zip(A,B)):
  if a1==b1:continue
  f,k=a1;t,l=b1;assert f==t
  row.update(step=f,base_id=k,pilot_id=l,first='pilot_blank' if not l else 'base_blank' if not k else 'substitution',space=tok[k]==' ' or tok[l]==' ')
  if not k or not l:
   nxt=next(((i,z) for i,z in (A if not k else B)[j:] if z),None)
   if nxt:row.update(same_next=nxt[1]==max(k,l),gap=nxt[0]-t)
  break
 out.append(row)
z=pd.DataFrame(out);z.to_csv(p/'first_event.csv',mode='x',index=False)
print(z.groupby(['short','first']).agg(n=('id','size'),same=('same_next','sum'),more=('moreD','sum')))
print(z[z.moreD].groupby(['short','first']).same_next.agg(['size','sum']))
print(a[a.short&(a.D_delta>0)].groupby('category').size())
print(a[a.short&(a.new_exact_join!='')][['id','ref','baseline','pilot']].to_string(index=False))
