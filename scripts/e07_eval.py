from e07_stream import *
import e05_parallel as ep
from e06_diag import samples,d,read,rate,align,edit_distance
import psutil,time,hashlib,json,sys,numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
out=d.parent/'E07'
names=['A','B80','B160','C','D80','D160']
def data():
    ep.setup()
    scores={r['pair']:r for j in range(4) for r in read(d/f'scores{j}.jsonl') if r['part']=='test'}
    for c in ['matched','original','speech']:
        rows=[r for r in json.loads((d/'panel.json').read_text()) if r['part']=='test'] if c=='matched' else ep.rows
        if c!='matched':old=json.loads((ep.p/f'locked_avg_{c}.json').read_text())
        for i,r in enumerate(rows):
            if c=='matched':
                a=samples(r)
                assert hashlib.blake2b(a,digest_size=16).hexdigest()==r['hash']
                x=a.astype('float32')/32768
                baseline=scores[r['pair']]['pred']['beam']
            else:
                x=ep.wave(c,i)
                assert old[i]['i']==i and hashlib.sha256(x).hexdigest()==old[i]['pcm']
                baseline=old[i]['tokens']
            yield c,i,r,torch.from_numpy(x),baseline

def replay(m,t,item,parity=False):
    c,i,r,x,baseline=item
    ref=r['text'].strip()
    first=None
    start=time.perf_counter()
    s=Stream(m)
    ready=time.perf_counter()-start
    for k in range(0,len(x),320):
        arrival=min(k+320,len(x))/16000
        a=time.perf_counter()
        ids=s.push(x[k:k+320])
        ready=max(ready,arrival)+(time.perf_counter()-a)
        if first is None and ids:first=ready
    a=time.perf_counter()
    ids=s.push(x[:0],True)
    ready+=time.perf_counter()-a
    elapsed=time.perf_counter()-start
    hyp=t.decode(ids).strip()
    if m.e07=='A':
        assert (hyp if c=='matched' else hashlib.sha256(bytes(ids)).hexdigest())==baseline,(c,i,hyp,baseline)
    if s.preview:
        assert all(b<=5120*j+s.need for j,b in enumerate(s.bounds))
    ops=Counter(op for op,*_ in align(ref.split(),hyp.split()))
    return dict(name=m.e07,c=c,i=i,lang=r['language'],group=r['group'],fast=rate(r)>=3.5,words=len(ref.split()),chars=len(ref),
            ce=edit_distance(ref,hyp),S=ops['S'],D=ops['D'],I=ops['I'],seconds=len(x)/16000,compute=elapsed,
            first=first,final=ready-arrival,parity=(offline(m,x)==ids if parity else None),
            rss=psutil.Process().memory_info().rss,pcm=hashlib.sha256(x.numpy()).hexdigest(),hyp=hyp)
def worker(name):
    path=out/(name+'.jsonl')
    done=list(read(path)) if path.exists() else []
    items=data()
    first=next(items)
    m,t=build(name)
    import itertools
    with path.open('a',encoding='utf8') as f:
        for n,item in enumerate(itertools.chain([first],items)):
            if n<len(done):
                assert (done[n]['c'],done[n]['i'])==item[:2]
                continue
            row=replay(m,t,item,item[1]%20==0)
            print(json.dumps(row),file=f,flush=True)
            assert row['parity']!=False,(name,n)
    return name
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name in pool.map(worker,sys.argv[1:] or names):print(name,flush=True)
