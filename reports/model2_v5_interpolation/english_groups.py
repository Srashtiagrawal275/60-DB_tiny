import pandas as pd,json
from pathlib import Path
from src.evaluation.metrics import edit_distance
p=Path(__file__).parent
d=pd.read_csv(p.parent/'model2_v5_english_investigation_phase2/paired.csv')
for pct in [25,50,75]:
 h={v['id']:v['hyp'] for v in json.loads((p/f'v1_cv27_india_dev_{pct}.json').read_text(encoding='utf8'))}
 d[str(pct)]=[edit_distance(r.split(),h[i].split()) for i,r in zip(d.id,d.ref)]
out=[]
for name,g in [('all',d),('short',d[d.seconds<4]),('long',d[d.seconds>=4])]:
 for u in ['36200','36450']:
  for pct in ['25','50','75']:
   delta=g[pct]-g['errors'+u];sp=delta.groupby(g.speaker).sum()
   out.append(dict(split=name,against=u,pilot_pct=pct,clips=len(g),improved=sum(delta<0),worse=sum(delta>0),tied=sum(delta==0),groups=len(sp),groups_better=sum(sp<0),groups_worse=sum(sp>0),groups_tied=sum(sp==0),net_delta=sum(delta)))
z=pd.DataFrame(out)
print(z[z.pilot_pct=='50'].to_string(index=False))
z.to_csv(p/'english_groups.csv',mode='x',index=False)
