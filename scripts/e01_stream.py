"""Independent CPU streaming path, 20ms packets, fixed one clip per language per condition."""
from e01_eval import *
from src.streaming.live_v5 import Session

@torch.inference_mode()
def stream():
    torch.set_num_threads(2)
    m,tok=load()
    heads=candidates(m)
    rows,wav,sel,test,other=panel()
    noises={}
    for ci,c in enumerate(conditions):
        if (out/f'{c}_stream.json').exists():continue
        records=[]
        for lang in langs:
            i=[i for i in test if rows[i]['lang']==lang][(ci*11+4)%60]
            x=signal(c,i,wav,other,noises)
            for name,h in heads.items():
                m.encoder.encoders[-1]=h
                sess=Session(m,tok,16000,1)
                start=time.perf_counter()
                first=None
                for j in range(0,len(x),320):
                    z=x[j:j+320,None]
                    if sess.feed(z,j) and first is None:first=(j+len(z))/16000
                end=time.perf_counter()
                sess.finish()
                done=time.perf_counter()
                f=sess.stream.front(torch.from_numpy(x)[None])
                offline=m.greedy_rnnt(f,torch.tensor([f.size(1)]))[0]
                records.append(dict(i=i,arm=name,lang=lang,seconds=len(x)/16000,compute=done-start,first=first,flush_ms=(done-end)*1000,
                                    parity=offline==sess.stream.dec['hyps'][0],offline=offline))
        freeze(f'{c}_stream.json',records)
        print(c,sum(r['parity'] for r in records),flush=True)
if __name__=='__main__':stream()
