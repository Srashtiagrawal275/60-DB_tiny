"""Paired source-group resampling. Positive deltas indicate regressions."""
from pathlib import Path
import numpy as np
import json,csv,sys
from collections import defaultdict
out=Path(__file__).resolve().parents[1]/'reports/E07'
names=['A','B80','B160','C','D80','D160']
def table(path,rows):
    with (out/path).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def main():
    preview='--progress' in sys.argv
    rng=np.random.default_rng(7107)
    scores=[];effects=[];lat=[]
    for condition,count in [('matched',174),('original',240),('speech',240)]:
        data={}
        for name in names:
            data[name]=[r for r in map(json.loads,(out/(name+'.jsonl')).read_text().splitlines()) if r['c']==condition]
            if not preview:assert len(data[name])==count
        n=min(map(len,data.values()))
        if not n:continue
        print(condition,n)
        for name,rs in data.items():
            rs=rs[:n]
            assert all(r['name']==name and r['i']==i and r['parity']!=False for i,r in enumerate(rs))
            assert all(all(r[k]==data['A'][i][k] for k in ('i','pcm','words','chars','group','fast','lang')) for i,r in enumerate(rs))
            first=[r['first'] for r in rs if r['first'] is not None]
            a,b=np.percentile(first,[50,95])*1000
            g,h=np.percentile([r['final'] for r in rs],[50,95])*1000
            lat.append(dict(panel=condition,name=name,n=n,no_partial=n-len(first),first50=a,first95=b,final50=g,final95=h,
                            rtf=sum(r['compute'] for r in rs)/sum(r['seconds'] for r in rs),
                            max_rss_mib=max(r['rss'] for r in rs)/2**20,parity=sum(r['parity']==True for r in rs)))
        for lang in ['all','en','hi','hi-en']:
            for rate in ['all','normal','fast']:
                idx=[i for i,r in enumerate(data['A'][:n]) if (lang=='all' or r['lang']==lang) and (rate=='all' or r['fast']==(rate=='fast'))]
                if not idx:continue
                groups={}
                cluster=np.array([groups.setdefault(data['A'][i]['group'],len(groups)) for i in idx])
                draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000 if not preview else 50).astype(float)
                def aggregate(rows):
                    mat=np.zeros((len(groups),6))
                    np.add.at(mat,cluster,[[rows[i][k] for k in ['S','D','I','ce','words','chars']] for i in idx])
                    return mat
                def rates(m):
                    return 100*np.stack([m[...,:3].sum(-1)/m[...,4],m[...,3]/m[...,5]],-1)
                boot={};point={}
                key=dict(panel=condition,language=lang,rate=rate,n=len(idx),groups=len(groups))
                for name in names:
                    m=aggregate(data[name])
                    t=m.sum(0)
                    point[name]=rates(t)
                    boot[name]=rates(draws@m)
                    delta=point[name]-point['A']
                    lo,hi=np.percentile(boot[name]-boot['A'],[2.5,97.5],axis=0)
                    scores.append(dict(**key,name=name,wer=point[name][0],cer=point[name][1],words=int(t[4]),chars=int(t[5]),
                         S=int(t[0]),D=int(t[1]),I=int(t[2]),sub_pct=100*t[0]/t[4],del_pct=100*t[1]/t[4],ins_pct=100*t[2]/t[4],
                         delta_wer=delta[0],lo=lo[0],hi=hi[0],delta_cer=delta[1],cer_lo=lo[1],cer_hi=hi[1]))
                if lang==rate=='all':print({k:round(v[0],2) for k,v in point.items()})
                for ms in ['80','160']:
                    for contrast,pairs in [('context_scaled',[('B'+ms,'A')]),('context_neutral',[('D'+ms,'C')]),
                                           ('scale_no_context',[('C','A')]),('scale_context',[('D'+ms,'B'+ms)]),
                                           ('interaction',[('D'+ms,'C'),('A','B'+ms)])]:
                        def diff(m):return sum(m[x]-m[y] for x,y in pairs)
                        lo,hi=np.percentile(diff(boot),[2.5,97.5],axis=0)
                        effects.append(dict(**key,ms=ms,effect=contrast,delta=diff(point)[0],lo=lo[0],hi=hi[0]))
    if not preview:
        table('metrics.csv',scores);table('effects.csv',effects);table('timing.csv',lat)
if __name__=='__main__':main()
