"""Parallel CPU E05 replay. Same ordered panel, hypotheses and metrics as e05_reserved.
Each process owns its own stream, retains no transcript in its progress files.
"""
from pathlib import Path
import time,os,json,hashlib,sys,math,statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
p=Path(__file__).resolve().parents[1]/'reports/E05'
parts=p/'parts'
conditions=['original','speech','cafe','traffic','office','kitchen','fast_cafe']
def configuration():
    lock=json.loads((p/'trained.json').read_text())
    arms={'avg':0,**{k:v['selected'] for k,v in lock['arms'].items() if v['selected']}}
    for k in ('repeat','diverse'):
        if arms.get(k)!=256:arms[k+'_fixed']=256
    return arms

def setup():
    global torch,m,tok,layers,base,xs,rows,sources,noises,loaded,lib,BeamState,BeamStream
    import e05_reserved as lib
    from e03_stream_beam import BeamState,BeamStream
    torch=lib.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows,xs=lib.check()
    m,tok=lib.load()
    layers=torch.nn.ModuleList([m.encoder.encoders[-2],m.encoder.encoders[-1],m.decoder,m.joiner])
    base=lib.deepcopy(layers.state_dict())
    dev=list(map(json.loads,(lib.root/'experiments/v5/v5_dev_vaani.jsonl').open(encoding='utf8')))
    bank=lib.np.load(lib.p/'dev_audio.npz')
    blocked={r['group'] for r in rows}|{r['group'] for r in lib.csv.DictReader((lib.root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig'))}
    sources=[bank[r['id']].astype('float32')/32768 for r in dev if r['group'] not in blocked and r['language']=='hi']
    assert len(sources)>=4
    noises={}
    loaded='avg'

def set_model(name,step):
    global loaded
    if name==loaded:return
    layers.load_state_dict(base if not step else torch.load(p/f'{name.split("_")[0]}_{step}.pt',map_location='cpu',weights_only=True))
    loaded=name

def wave(c,i):
    if c=='speech':
        return lib.mix(xs[i],lib.np.concatenate([sources[(i+j)%len(sources)] for j in range(4)]),10,i)
    return lib.signal(c,i,xs,sources,noises)

def one(name,c,i,x,parity=False):
    r=rows[i]
    t=time.perf_counter()
    stream=BeamStream(m)
    first=None;first_compute=None
    for j in range(0,len(x),320):
        ids=stream.push(torch.from_numpy(x[j:j+320]))
        if ids and first is None:
            first=min(len(x),j+320)/16000
            first_compute=time.perf_counter()-t
    flush=time.perf_counter()
    seq=stream.push(torch.empty(0),True)
    end=time.perf_counter()
    ref=r['text'].strip();hyp=tok.decode(seq).strip()
    ops=lib.Counter(op for op,*_ in lib.align(ref.split(),hyp.split()))
    record=dict(i=i,arm=name,c=c,lang=r['language'],words=len(ref.split()),S=ops['S'],D=ops['D'],I=ops['I'],chars=len(ref),CE=lib.edit_distance(ref,hyp),
        seconds=len(x)/16000,compute=end-t,first=first,first_compute=first_compute,flush_ms=(end-flush)*1000,
        pcm=hashlib.sha256(x).hexdigest(),tokens=hashlib.sha256(bytes(seq)).hexdigest())
    if parity:
        feats=stream.front(torch.from_numpy(x)[None])
        enc,_=m.encode(feats,torch.tensor([feats.size(1)]))
        record['parity']=seq==BeamState(m).advance(enc)
    return record

def worker(args):
    name,step,c,shard,count=args
    filename=parts/f'{name}_{step}_{c}_{shard}.json'
    if filename.exists():return 0
    with torch.inference_mode():
        set_model(name,step)
        rr=[one(name,c,i,wave(c,i)) for i in range(shard,len(rows),count)]
    tmp=filename.with_suffix('.tmp')
    tmp.write_text(json.dumps(rr))
    tmp.rename(filename)
    return len(rr)

def bulk(workers):
    parts.mkdir(exist_ok=True)
    arms=configuration()
    shards=20
    jobs=[(name,step,c,j,shards) for name,step in arms.items() for c in conditions for j in range(shards)]
    start=time.monotonic()
    done=0
    with ProcessPoolExecutor(max_workers=workers,initializer=setup) as pool:
        tasks=[pool.submit(worker,a) for a in jobs]
        for k,future in enumerate(as_completed(tasks),1):
            done+=future.result()
            if k%10==0 or k==len(jobs):
                print(k,'of',len(jobs),done,'new',round(time.monotonic()-start),'s',flush=True)
    reference={}
    for name,step in arms.items():
        for c in conditions:
            data=sorted([r for j in range(shards) for r in json.loads((parts/f'{name}_{step}_{c}_{j}.json').read_text())],key=lambda r:r['i'])
            assert [r['i'] for r in data]==list(range(240))
            for r in data:
                key=c,r['i']
                assert r['pcm']==reference.setdefault(key,r['pcm'])
            path=p/f'locked_{name}_{c}.json'
            if path.exists():assert json.loads(path.read_text())==data
            else:path.write_text(json.dumps(data))

def benchmark():
    setup()
    arms=configuration()
    results=[]
    with torch.inference_mode():
        for ci,c in enumerate(conditions):
            for k,name in enumerate(arms):
                set_model(name,arms[name])
                gold=json.loads((p/f'locked_{name}_{c}.json').read_text())
                for lang in ('en','hi','hi-en'):
                    i=[j for j,r in enumerate(rows) if r['language']==lang][(ci*11+4)%80]
                    r=one(name,c,i,wave(c,i),True)
                    assert all(gold[i][a]==r[a] for a in ['tokens','pcm','S','D','I','CE'])
                    results.append(r)
            print(c,'confirmed',len(results),flush=True)
    summary={}
    for name in arms:
        rr=[r for r in results if r['arm']==name]
        summary[name]=dict(n=len(rr),parity=sum(r['parity'] for r in rr),rtf=sum(r['compute'] for r in rr)/sum(r['seconds'] for r in rr),
            first_count=sum(r['first'] is not None for r in rr),median_audio_s=statistics.median(r['first'] for r in rr if r['first'] is not None),
            flush_ms=statistics.median(r['flush_ms'] for r in rr),p95_flush_ms=float(lib.np.percentile([r['flush_ms'] for r in rr],95)))
    (p/'timed_stream.json').write_text(json.dumps(results))
    (p/'stream_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':
    if sys.argv[1]=='benchmark':benchmark()
    else:bulk(int(sys.argv[1]))
