"""Aggregate strict scores and paired speaker bootstrap on the fixed VAANI development panel."""
import csv,json,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

p=Path('reports')
meta=list(csv.DictReader((p/'model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig')))
dev={r['id']:r for r in map(json.loads,open('experiments/v5/v5_dev_vaani.jsonl',encoding='utf8'))}
assert len(meta)==300 and all(dev[r['id']]['text']==r['reference'] and dev[r['id']]['group']==r['group'] for r in meta)
assert hashlib.sha256(json.dumps([(r['id'],r['reference'],r['group']) for r in meta]).encode()).hexdigest()=='ccce78202380703bead8a1a3f92e0d3e16eccd7a7b213e9d09ed575366717290'
data=defaultdict(dict)
for name in ['B01','F01','J01']:
    path=p/(name+'.csv')
    if not path.exists():continue
    with path.open() as f:
        for r in csv.DictReader(f):
            key=name+'_'+list(r.values())[3]
            i=int(r['index'])
            assert r['lang']==meta[i]['lang']
            a=data[r['condition'],key]
            assert i not in a
            a[i]=np.array([int(r[k]) for k in ['words','chars','S','D','I','CE']])
for cond,key in list(data):
    if key=='J01_babble':
        data[cond,'J01_vs_clean']=data[cond,key]
summary=[]
for (cond,key),a in data.items():
    assert len(a)==300
    base=data[cond,'J01_clean' if key=='J01_vs_clean' else 'B01_0']
    for lang in ['all','en','hi','hi-en']:
        ids=[i for i in sorted(a) if lang=='all' or meta[i]['lang']==lang]
        if lang!='all':assert len(ids)==100
        slices={'all':ids}
        if cond=='original' and lang!='all':
            order=sorted(ids,key=lambda i:a[i][0]/float(meta[i]['seconds']))
            slices.update(slow25=order[:25],fast25=order[-25:])
        for rate,indices in slices.items():
            totals=sum(a[i] for i in indices)
            w,c,s,d,ins,e=totals
            clusters=defaultdict(lambda:np.zeros(2))
            for i in indices:
                assert np.array_equal(a[i][:2],base[i][:2])
                clusters[meta[i]['group']]+=[sum((a[i]-base[i])[2:5]),a[i][0]]
            z=np.array(list(clusters.values()))
            draws=z[np.random.default_rng(57).integers(len(z),size=(2000,len(z)))].sum(1)
            lo,hi=np.percentile(100*draws[:,0]/draws[:,1],[2.5,97.5])
            metrics=[100*(s+d+ins)/w,100*e/c,100*s/w,100*d/w,100*ins/w,100*z[:,0].sum()/w,lo,hi]
            row=[cond,key,lang,rate,len(indices),len(z),w,*[round(x,3) for x in metrics]]
            summary.append(row)
            if lang=='all' and key in ('B01_0','J01_clean','J01_babble'):print(*row[:2],*row[7:])
with (p/'v5_trials_summary.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow('condition,trial,lang,rate,n,groups,words,WER,CER,S,D,I,delta_pp,low95,high95'.split(','))
    out.writerows(summary)
print(hashlib.sha256(json.dumps([(r['id'],r['reference'],r['group']) for r in meta]).encode()).hexdigest())
