from token_test import *
import numpy as np
from scripts.audit_v5_languages import align
from src.evaluation.metrics import edit_distance
def metrics(r):
    a=r['text'];b=r['hyp']
    v=collections.Counter(x[0] for x in align(a.split(),b.split()))
    return [len(a.split()),len(a),v['S'],v['D'],v['I'],edit_distance(a,b),int(a==b)]
def calc(names):
    records=[list(read(D/(n+'.jsonl'))) for n in names]
    assert all(len(a)==240 and [r['id'] for r in a]==[r['id'] for r in records[0]] for a in records)
    a=np.array([[metrics(r) for r in rows] for rows in records])
    for l in ('all','en','hi','hi-en','fast'):
        gr=collections.defaultdict(lambda:np.zeros((len(names),7)))
        for i,r in enumerate(records[0]):
            if l=='all' or r['language']==l or (l=='fast' and len(r['text'].split())*16000>=3.5*r['n']):gr[r['group']]+=a[:,i]
        n=len(gr)
        z=np.stack(list(gr.values()))
        weights=np.random.default_rng(111).multinomial(n,np.full(n,1/n),5000)
        draw=(weights@z.reshape(n,-1)).reshape(5000,len(names),7)
        wer=100*draw[:,:,2:5].sum(2)/draw[:,:,0]
        for j,m in enumerate(names):
            w,c,s,d,i,e,exact=z[:,j].sum(0)
            cnt=sum(1 for r in records[0] if l in ('all',r['language']) or (l=='fast' and len(r['text'].split())*16000>=3.5*r['n']))
            for k in ([0,1] if names[0]=='base' and j>1 else [0]):
                delta=wer[:,j]-wer[:,k]
                out.append(dict(arm=m,lang=l,n=cnt,groups=n,wer=100*(s+d+i)/w,cer=100*e/c,S=s,D=d,I=i,exact=exact,vs=names[k],delta=100*(s+d+i-z[:,k,2:5].sum())/w,lo=np.percentile(delta,2.5),hi=np.percentile(delta,97.5)))
                if l=='all':print(m,names[k],*[round(out[-1][key],2) for key in ['wer','cer','delta','lo','hi']])
out=[]
calc(['ctc101','ctc512','ctc1024'])
calc(['long101','long512','long1024'])
if '--ctc' not in sys.argv:
    calc(['base','control','capacity','memory'])
    with (D/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
