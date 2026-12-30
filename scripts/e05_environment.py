from pathlib import Path
from collections import defaultdict
import numpy as np,json
p=Path('reports/E05')
rows=list(map(json.loads,(p/'reserved.jsonl').open(encoding='utf8')))
for model in ['avg','repeat','repeat_fixed']:
 a=defaultdict(lambda:np.zeros(2))
 for c in ['cafe','office','kitchen','traffic']:
  rr=lambda name:json.loads((p/f'locked_{name}_{c}.json').read_text())
  for x,y in zip(rr('diverse'),rr(model),strict=True):
   assert x['i']==y['i']
   a[rows[x['i']]['group']]+=[sum(x[k]-y[k] for k in 'SDI'),x['words']]
 z=np.stack(list(a.values()));n=len(a)
 b=np.random.default_rng(7302).multinomial(n,np.ones(n)/n,5000)@z
 print(model,z.sum(0),100*z[:,0].sum()/z[:,1].sum(),np.percentile(100*b[:,0]/b[:,1],[2.5,97.5]))
