"""Pilot optimizer preflight. One full update for each scheduled context, no release checkpoint."""
from v6 import *
from e05_train import samples,load,LogMel
from src.training.v5_r1 import losses
from src.data.packed import feature_lengths
import time,random,hashlib,shutil,numpy as np
def run():
    plan=json.loads((D/'inputs.json').read_bytes())
    b=(D/'pilot.jsonl').read_bytes()
    assert hashlib.sha256(b).hexdigest()==plan['sha256']
    assert hashlib.sha256((ROOT/'reports/E11/sp1024.model').read_bytes()).hexdigest()==plan['tokenizer_sha256']
    rows=list(map(json.loads,b.splitlines()))
    torch.manual_seed(620);random.seed(620)
    m=V6();v,_=load()
    m.set_cmvn(v.cmvn_mean,v.cmvn_std);del v
    assert torch.cuda.mem_get_info()[0]>2400000000
    m.cuda().train();front=LogMel().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=2e-5,foreach=False)
    timings=[]
    for i in range(4):
        block=rows[i*12:i*12+12];size=block[0]['chunk']
        assert all(a['step']==i+1 and a['chunk']==size for a in block)
        m.context(size);m.set_batch_count(i)
        start=time.monotonic();opt.zero_grad(set_to_none=True);vals=[]
        for j in range(4):
            group=block[j::4]
            x=[]
            for r in group:
                a=samples(r)
                assert hashlib.blake2b(a,digest_size=16).hexdigest()==r['digest']
                x.append(torch.tensor(a.astype('float32')/32768))
            feat=front(nn.utils.rnn.pad_sequence(x,batch_first=True).cuda())
            lens=feature_lengths(torch.tensor(list(map(len,x)),device='cuda'))
            y=[torch.tensor(r['target'],device='cuda') for r in group]
            loss,rn,ct,valid=losses(m,feat,lens,torch.cat(y),torch.tensor(list(map(len,y)),device='cuda'))
            assert valid.all() and torch.isfinite(loss)
            (loss/4).backward();vals.append(float(loss))
        norm=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize()
        timings.append(dict(step=i+1,chunk=size,seconds=time.monotonic()-start,loss=np.mean(vals),norm=float(norm),allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
        print(timings[-1],flush=True)
    (D/'preflight.json').write_text(json.dumps(timings,indent=2))
if __name__=='__main__':run()
