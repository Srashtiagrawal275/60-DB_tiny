from pathlib import Path
import sys,time,hashlib,json,os,platform
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parents[1]/'scripts'),str(D.parents[1]),str(Path(sys.prefix)/'live_deps')]
import torch,numpy as np,psutil
from src.streaming.live_v5 import load,CK,TOK,sha,V5Stream
from e03_stream_beam import BeamStream
torch.set_num_threads(1);torch.set_num_interop_threads(1)
clock=time.perf_counter
def run(mode):
    out=D/os.getenv('E08_ISO','')
    ps=psutil.Process();start=clock();m,t=load();elapsed=clock()-start
    meta=dict(mode=mode,load=elapsed,rss=ps.memory_info().rss,params=m.num_params(),vocab=len(t),python=sys.version,torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),model=sha(CK),tok=sha(TOK),bytes=CK.stat().st_size,os=platform.platform())
    with (out/(mode+'.json')).open('x') as f:json.dump(meta,f)
    with (out/'audio.f32').open('rb') as b,(out/(mode+'.jsonl')).open('x') as f,torch.inference_mode():
        for r in map(json.loads,(out/'panel.jsonl').open()):
            b.seek(r['offset']);buf=b.read(r['n']*4);assert hashlib.sha256(buf).hexdigest()==r['pcm']
            x=torch.from_numpy(np.frombuffer(buf,dtype='<f4').copy())
            try:
                first=None;cpu=time.process_time();start=clock()
                s=(V5Stream if mode=='greedy' else BeamStream)(m)
                ready=clock()-start
                for j in range(0,len(x),320):
                    a=clock();h=s.push(x[j:j+320]);ready=max(ready,min(j+320,len(x))/16000)+clock()-a
                    if h and first is None:first=ready
                a=clock();s.push(x[:0],True);text=t.decode(s.dec['hyps'][0]);end=clock()
                v=dict(hyp=text,elapsed=end-start,cpu=time.process_time()-cpu,first=first,final=ready+end-a-len(x)/16000,rss=ps.memory_info().rss,peak=ps.memory_info().peak_wset,error=None)
            except Exception as e:v=dict(error=repr(e))
            print(json.dumps(dict(uid=r['uid'],mode=mode,**v)),file=f,flush=True)
    assert sha(CK)==meta['model'] and sha(TOK)==meta['tok']
if __name__=='__main__':run(sys.argv[1])




