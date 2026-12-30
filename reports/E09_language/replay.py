"""Offline replay only. Each worker loads a private model."""
from pathlib import Path
import sys,json,hashlib,time,os,subprocess
D=Path(__file__).resolve().parent
B=D.parent/'TINYASR_BENCHMARK'
root=D.parents[1]
sys.path[:0]=[str(B),str(root/'scripts'),str(root),str(Path(sys.prefix)/'live_deps')]
def worker(i):
    import torch,numpy as np
    from src.streaming.live_v5 import load,sha,CK,TOK,HASH,THASH
    from e03_stream_beam import BeamStream
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m,t=load()
    vocab=json.loads(TOK.read_bytes())['itos']
    block=[j for j,x in enumerate(vocab) if any(0x900<=ord(c)<=0x97f for c in x)]
    assert block and 0 not in block
    def mask(layer,inputs,out):
        return out.index_fill(-1,idx,float('-inf'))
    idx=torch.tensor(block)
    def run(x,lang):
        hook=m.joiner.output_linear.register_forward_hook(mask) if lang=='en' else None
        try:
            a=time.perf_counter()
            s=BeamStream(m)
            for packet in x.split(320):s.push(packet)
            s.push(x[:0],True)
            return t.decode(s.dec['hyps'][0]),time.perf_counter()-a
        finally:
            if hook:hook.remove()
    with torch.inference_mode(),(D/f'part{i}.jsonl').open('x',encoding='utf8') as log:
        for folder in [B,B/'control']:
            panel=[json.loads(l) for l in (folder/'panel.jsonl').read_bytes().splitlines()]
            base={r['uid']:r['hyp'] for r in map(json.loads,(folder/'beam.jsonl').read_bytes().splitlines())}
            cases=[r for r in panel if r['lang']=='en'][i::3]
            with (folder/'audio.f32').open('rb') as f:
                for j,r in enumerate(cases):
                    f.seek(r['offset']);buf=f.read(4*r['n'])
                    assert hashlib.sha256(buf).hexdigest()==r['pcm']
                    x=torch.from_numpy(np.frombuffer(buf,dtype='<f4').copy())
                    hyp,sec=run(x,'en')
                    assert not any(0x900<=ord(c)<=0x97f for c in hyp)
                    if j<3:assert run(x,'auto')[0]==base[r['uid']]
                    print(json.dumps(dict(uid=r['uid'],hyp=hyp,seconds=sec,baseline_rechecked=j<3)),file=log,flush=True)
    assert sha(CK)==HASH and sha(TOK)==THASH
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:
        jobs=[subprocess.Popen([sys.executable,__file__,str(i)]) for i in range(3)]
        assert [p.wait() for p in jobs]==[0]*3
