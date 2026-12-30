import torch,random
from src.streaming.v5_r1 import V5Stream
from src.training.v5_r1 import INIT,Zipformer2Transducer
from src.data.packed import PackedAudio
from scripts.v5_r1_data import PD
torch.set_num_threads(2);torch.manual_seed(0)
ck=torch.load(INIT,map_location='cpu',weights_only=False)
m=Zipformer2Transducer(80,101,**ck['meta']['preset']).eval()
m.load_state_dict(ck['model'])
@torch.no_grad()
def check(w,name):
    results=[]
    for step in [max(len(w),1),317]:
        stream=V5Stream(m);ids=[]
        for p in w.split(step):ids.extend(stream.push(p))
        ids.extend(stream.push(w[:0],final=True))
        assert stream.closed
        try:stream.push(w[:0])
        except RuntimeError:pass
        else:raise AssertionError('second flush')
        results.append(ids)
    assert results[0]==results[1]
    x=stream.front(w[None])
    n=int(m.output_lengths(torch.tensor([x.size(1)]))[0])
    assert stream.frames==n
    off=m.greedy_rnnt(x,torch.tensor([x.size(1)]))[0] if n else []
    print(name,len(w),n,len(ids),len(off),ids==off,flush=True)
for n in [0,1,399,400,1599,1679,1680,1681,1999,2000,7439,7440,7441,12559,12560,12561,15377]:
    check(torch.randn(n)*.01,'noise')
for name,indices in [('v1_val',[826,1405,5]),('v1_cv27_india_dev',[2])]:
    ds=PackedAudio(PD,name)
    for i in indices:
        w=torch.tensor(ds.wav(i));check(w,ds.items[i]['source'])
        check(w[:-137],ds.items[i]['source']+'-cut')
