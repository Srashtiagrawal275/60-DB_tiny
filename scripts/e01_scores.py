"""Paired bootstrap over speaker groups, keeping all acoustic variants together."""
from pathlib import Path
import numpy as np,json,csv
from collections import defaultdict
out=Path('reports/E01')
def read(name):return json.loads((out/(name+'.json')).read_text())
meta=list(csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')))
test=read('panel')['test']
arms=['avg','enc0','enc25','enc50']
langs=['en','hi','hi-en']
conditions=['original','cafe','traffic','speech','fast_cafe','office','kitchen']
data={}
for c in conditions:
    records=read(c)
    assert len(records)==len(arms)*len(test)
    data[c]={(r['arm'],r['i']):r for r in records}
summary=[]
for c in conditions+['natural_fast','noise_pool']:
    for l in ['all']+langs:
        ids=[i for i in test if l=='all' or meta[i]['lang']==l]
        if c=='natural_fast':
            ids=[i for lang in langs for i in sorted([j for j in ids if meta[j]['lang']==lang],
                key=lambda j:len(meta[j]['reference'].split())/float(meta[j]['seconds']))[-15:]]
        cs=['cafe','traffic','speech','office','kitchen'] if c=='noise_pool' else ['original' if c=='natural_fast' else c]
        grouped=defaultdict(lambda:np.zeros((4,6)))
        for i in ids:
            for cond in cs:
                for j,arm in enumerate(arms):
                    r=data[cond][arm,i]
                    grouped[meta[i]['group']][j]+=[r[k] for k in ('words','chars','S','D','I','CE')]
        a=np.stack(list(grouped.values()))
        n=len(a)
        counts=np.random.default_rng(101).multinomial(n,np.full(n,1/n),size=5000)
        errors=a[:,:,2:5].sum(-1)
        boot=100*(counts@errors)/(counts@a[:,:,0])
        for j,arm in enumerate(arms):
            w,ch,s,d,ins,ce=a[:,j].sum(0)
            m=[100*(s+d+ins)/w,100*ce/ch,100*s/w,100*d/w,100*ins/w]
            for b in (0,1):
                diff=boot[:,j]-boot[:,b]
                m.extend([100*(errors[:,j]-errors[:,b]).sum()/w,*np.percentile(diff,[2.5,97.5])])
            row=[c,l,arm,len(ids),n,int(w),*[round(float(x),3) for x in m]]
            summary.append(row)
with (out/'scores.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('condition,language,arm,clips,groups,words,WER,CER,S,D,I,delta,lo,hi,vs_clean,lo_clean,hi_clean'.split(','))
    w.writerows(summary)
for c in conditions+['natural_fast','noise_pool']:
    s=[r for r in summary if r[0]==c and r[1]=='all']
    print(c,[r[6] for r in s],[(r[12],r[13]) for r in s[1:]])
if all((out/f'{c}_stream.json').exists() for c in conditions):
    stats={}
    for arm in arms:
        rr=[(c,r) for c in conditions for r in read(c+'_stream') if r['arm']==arm]
        stats[arm]=dict(n=len(rr),cpu_equal=sum(r['parity'] for c,r in rr),
            cpu_gpu_equal=sum(r['offline']==data[c][arm,r['i']]['ids'] for c,r in rr),
            rtf=sum(r['compute'] for c,r in rr)/sum(r['seconds'] for c,r in rr),
            first_audio_median=np.median([r['first'] for c,r in rr if r['first']]),
            flush_ms_median=np.median([r['flush_ms'] for c,r in rr]))
    (out/'stream_summary.json').write_text(json.dumps(stats,indent=2))
    print(stats)
