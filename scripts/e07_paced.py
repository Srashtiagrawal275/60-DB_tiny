"""Wall-clock 20 ms packet replay. One active stream, shared laptop with evaluation workers."""
from e07_eval import *
import gc,random
def main():
    torch.set_num_threads(1)
    proc=psutil.Process()
    rng=random.Random(7107)
    rows=[r for r in json.loads((d/'panel.json').read_text()) if r['part']=='test']
    selected=[]
    for l in ['en','hi','hi-en']:
        for fast in (False,True):
            ids=[i for i,r in enumerate(rows) if r['language']==l and (rate(r)>=3.5)==fast]
            selected.append(rng.sample(ids,4))
    path=out/'paced.jsonl'
    done={(r['name'],r['i']) for r in read(path)} if path.exists() else set()
    with path.open('a') as f:
        for group in zip(*selected):
            order=names.copy()
            rng.shuffle(order)
            for name in order:
                m,tok=build(name)
                Stream(m).push(torch.zeros(11000),True)
                for i in group:
                    if (name,i) in done:continue
                    x=torch.from_numpy(samples(rows[i]).astype('float32')/32768)
                    chunks=x.split(320)
                    s=Stream(m)
                    start=time.perf_counter()
                    cpu=time.process_time()
                    first=None
                    for j,a in enumerate(chunks):
                        due=start+min((j+1)*320,len(x))/16000
                        wait=due-time.perf_counter()
                        if wait>0:time.sleep(wait)
                        ids=s.push(a)
                        if first is None and ids:first=time.perf_counter()-start
                    ids=s.push(x[:0],True)
                    final=time.perf_counter()-start-len(x)/16000
                    used=time.process_time()-cpu
                    print(json.dumps(dict(name=name,i=i,first=first,final=final,cpu=used,seconds=len(x)/16000,
                        rss=proc.memory_info().rss,hyp=tok.decode(ids).strip())),file=f,flush=True)
                    del s
                del m
                gc.collect()
if __name__=='__main__':main()
