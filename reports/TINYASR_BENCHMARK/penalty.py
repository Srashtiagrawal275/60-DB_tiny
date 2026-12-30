"""Paired noise penalty, including difference in differences for same prompts."""
from score import *
def penalties():
    s=rows('recording_predictions')
    rng=np.random.default_rng(811);out=[]
    for lang in ('en','hi','hi-en'):
        by={(r['condition'],r['id']):r for r in s if r['lang']==lang}
        ids=[i for c,i in by if c=='original']
        assert len(ids)==36
        idx=rng.integers(36,size=(5000,36))
        for c in ['cafe','speech']+(['en_speech'] if lang=='en' else []):
            for metric in ['WE','CE','S','D','I']:
                def counts(m):
                    pairs=[]
                    for i in ids:
                        x,y=by['original',i],by[c,i]
                        assert x['ref']==y['ref'] and x['group']==y['group']
                        a,b=[r['results'][m]['normalized'] for r in (x,y)]
                        pairs.append([b[metric]-a[metric],a['C' if metric=='CE' else 'W']])
                    return np.array(pairs)
                for m in modes[:-1]+['beam_minus_live']:
                    v=counts(m) if m!='beam_minus_live' else counts('beam')
                    if m=='beam_minus_live':v[:,0]-=counts('live')[:,0]
                    z=v[idx].sum(1);d,n=v.sum(0)
                    lo,hi=np.percentile(100*z[:,0]/z[:,1],[2.5,97.5])
                    out.append(dict(lang=lang,condition=c,metric=metric,mode=m,additional=d,denom=n,delta=100*d/n,lo=lo,hi=hi))
    write('penalty.csv',out)
if __name__=='__main__':penalties()
