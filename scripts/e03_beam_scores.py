"""E03 beam vs V5 paired, resampling group labels across conditions."""
import csv,json,numpy as np
from pathlib import Path
from collections import defaultdict
p=Path('reports/E03')
read=lambda f:json.loads(f.read_text())
meta=list(csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')))
test=read(Path('reports/E01/panel.json'))['test']
langs=['en','hi','hi-en']
noise=['cafe','traffic','speech','office','kitchen']
cases=['original','fast_cafe']+noise
a={};stream=[]
for c in cases:
    greedy={r['i']:sum(r[k] for k in 'SDI') for r in read(Path('reports/E01')/(c+'.json')) if r['arm']=='avg'}
    rr=read(p/f'beam_{c}.json')
    assert len(rr)==180 and all(r.get('historical_match',True) for r in rr)
    a[c]={r['i']:np.array([greedy[r['i']],sum(r[k] for k in 'SDI'),r['words']]) for r in rr}
    stream.extend(r for r in rr if 'parity' in r)
cross=read(p/'beam_cross.json')
assert len(cross)==180
a['cross']={r['i']:np.array([r['greedy'],r['beam'],r['words']]) for r in cross}
stream.extend(r for r in cross if 'parity' in r)
rows=[]
for c in cases+['natural_fast','noise_pool','cross']:
    if c=='cross':
        meta=[dict(r,lang=r['language']) for r in map(json.loads,(p/'cross_source.jsonl').open(encoding='utf8'))]
        test=list(range(180))
    for l in ['all']+langs:
        ids=[i for i in test if l=='all' or meta[i]['lang']==l]
        if c=='natural_fast':
            ids=[i for lang in langs for i in sorted([j for j in ids if meta[j]['lang']==lang],
                key=lambda j:len(meta[j]['reference'].split())/float(meta[j]['seconds']))[-15:]]
        cs=noise if c=='noise_pool' else ['original' if c=='natural_fast' else c]
        groups=defaultdict(lambda:np.zeros(3))
        for i in ids:
            groups[meta[i]['group']]+=sum(a[key][i] for key in cs)
        g=np.stack(list(groups.values()))
        n=len(g)
        b=np.random.default_rng(101).multinomial(n,np.full(n,1/n),size=5000)@g
        lo,hi=np.percentile(100*(b[:,1]-b[:,0])/b[:,2],[2.5,97.5])
        x,y,w=g.sum(0)
        row=[c,l,len(ids),n,int(w),int(x),int(y),*[round(v,3) for v in (100*x/w,100*y/w,100*(y-x)/w,lo,hi)]]
        rows.append(row)
        if l=='all':print(row)
with (p/'beam_scores.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow('condition,language,clips,groups,words,baseline_errors,beam_errors,baseline_WER,beam_WER,delta_pp,lo95,hi95'.split(','))
    w.writerows(rows)
metrics=dict(n=len(stream),equal=sum(r['parity'] for r in stream),rtf=sum(r['compute'] for r in stream)/sum(r['seconds'] for r in stream),first_audio_median=np.median([r['first'] for r in stream if r['first']]))
print(metrics)
(p/'beam_stream.json').write_text(json.dumps(metrics))
