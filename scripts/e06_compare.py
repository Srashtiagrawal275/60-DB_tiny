from pathlib import Path
import numpy as np,json
from collections import defaultdict
d=Path('reports/E06')
def read(name):return [json.loads(a) for a in (d/name).read_text().splitlines()]
rng=np.random.default_rng(611)
def report(rows):
    a=defaultdict(lambda:np.zeros(3))
    for r in rows:a[r['group']]+=np.array([r['base'],r['final'],r['words']])
    mat=np.array(list(a.values()))
    b=mat[rng.integers(len(a),size=(5000,len(a)))].sum(1)
    delta=(b[:,1]-b[:,0])*100/b[:,2]
    print(len(rows),len(a),np.round(100*mat.sum(0)[:2]/mat.sum(0)[2],2),np.round(np.percentile(delta,[2.5,97.5]),2))
rows=[r for i in range(4) for r in read(f'final{i}.jsonl')]
for c,n in [('matched',174),('original',240),('speech',240)]:
 rs=[r for r in rows if r['c']==c]
 if len(rs)!=n:continue
 assert sorted(r['i'] for r in rs)==list(range(n))
 print(c,'raw then bounded endpoint')
 report(rs)
 for r in rs:
    if not 1<=r['sec']<=12:r['final']=r['base']
 for l in ['all','en','hi','hi-en','fast']:
    sub=[r for r in rs if l=='all' or r['lang']==l or (l=='fast' and r['wps']>=3.5)]
    print(l,end=' ');report(sub)
 print('median/p95 compute',np.round(np.percentile([r['cost'] for r in rs],[50,95]),3))
rs=read('factor.jsonl')
if len(rs)==174:
 print('parity',np.sum([r['parity'] for r in rs],0))
 for i,name in enumerate(['stream','past','future','all attention','full conv','full']):
    print(name,end=' ');report([dict(group=r['pair'],base=r['errors'][0],final=r['errors'][i],words=r['words']) for r in rs])
