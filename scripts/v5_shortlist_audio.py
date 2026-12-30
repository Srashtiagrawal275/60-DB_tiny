"""Run once, then run v5_shortlist_report.py. All source files read-only."""
from v5_listening_sample import ROOT,CL,PD,jl,sha,SR
import numpy as np, hashlib,json
R=ROOT/'reports'
P=CL/'candidate_train_manifest.jsonl'
A=CL.parent/'data_audit/rows.jsonl'
def path(d):
    return str(PD/d['pcm_set'])+'.pcm'
if __name__=='__main__':
    hashes=json.loads((CL.parent/'listening_validation/sample_summary.json').read_text())['inputs_sha256_unchanged']
    for p in (P,A): assert sha(p)==hashes[str(p)]
    R.mkdir(exist_ok=True)
    sets={}
    for d in jl(P): sets.setdefault(path(d),[]).append((d['offset'],d['n'],d['id']))
    with (R/'v5_audio.jsonl').open('w',encoding='utf8') as out:
        for f,rows in sets.items():
            print(f,len(rows),flush=True)
            m=np.memmap(f,'<i2','r')
            for i,n,k in sorted(rows):
                x=m[i:i+n]
                assert len(x)==n and i>=0
                w=x.astype('f')/32768
                e=(w[:n//160*160].reshape(-1,160)**2).mean(1)
                top=float(np.partition(e,int(.9*len(e)))[int(.9*len(e))])
                def db(v):return round(float(10*np.log10(max(v,1e-10))),2)
                a=abs(w)
                out.write(json.dumps(dict(id=k,seconds=n/SR,sample_rate=SR,channels=1,rms_dbfs=db(np.mean(w*w)),peak=round(float(a.max()),6),silence_pct=round(float((e<1e-5).mean()*100),2),rail_pct=round(float((a>.999).mean()*100),5),start_db=db(e[:3].max()),end_db=db(e[-3:].max()),p90_db=db(top),first=round(float(a[0]),5),last=round(float(a[-1]),5),digest=hashlib.blake2b(x,digest_size=16).hexdigest()))+'\n')
            del m
