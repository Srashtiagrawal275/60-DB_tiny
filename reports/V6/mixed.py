"""V6-only weight storage prototype. CPU reference unpacking is not a mobile kernel."""
from v6 import *
import math,hashlib,tempfile,collections
def pack(m):
    out={}
    for k,w in m.state_dict().items():
        w=w.detach().cpu().contiguous()
        assert w.isfinite().all()
        if w.ndim<2 or not w.is_floating_point():
            out[k]=(32,w)
            continue
        bits=4 if k.startswith('encoder.') else 8
        a=w.reshape(w.size(0),-1)
        group=64 if bits==4 else a.size(1)
        a=nn.functional.pad(a,(0,(-a.size(1))%group)).reshape(-1,group)
        limit=(1<<(bits-1))-1
        scales=a.abs().amax(1,keepdim=True)/limit
        if bits==4:scales=scales.half()
        scales.masked_fill_(scales==0,1.)
        assert scales.isfinite().all()
        q=(a/scales.float()).round().clamp(-limit,limit).to(torch.int8).flatten()
        if bits==4:
            q=(q+8).byte()
            q=q[::2]|(q[1::2]<<4)
        out[k]=(bits,q,scales,list(w.shape))
    return out
def unpack(state):
    result={}
    for k,item in state.items():
        if item[0]==32:result[k]=item[1];continue
        bits,q,s,shape=item
        if bits==4:q=torch.stack([q&15,q>>4],dim=1).to(torch.int8)-8
        a=q.float().reshape(len(s),-1)*s.float()
        result[k]=a.reshape(shape[0],-1)[:,:math.prod(shape[1:])].reshape(shape)
    return result
def export(model,path):
    with path.open('xb') as f:
        torch.save(dict(format='60db-v6-mix1',config=CFG,tokenizer=tokenizer().record(),weights=pack(model)),f)
if __name__=='__main__':
    torch.manual_seed(620)
    m=V6().eval()
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        p=Path(tmp)/'test.pt'
        export(m,p)
        payload=torch.load(p,map_location='cpu',weights_only=True)
        assert payload['tokenizer']==tokenizer().record()
        w=payload['weights'];a=unpack(w)
        params=collections.Counter()
        for k,y in m.state_dict().items():
            v=w[k];params[v[0]]+=y.numel()
            if v[0]==32:assert torch.equal(a[k],y)
            else:
                group=64 if v[0]==4 else math.prod(y.shape[1:])
                scale=v[2].float().expand(-1,group).reshape(y.size(0),-1)[:,:math.prod(y.shape[1:])].reshape(y.shape)
                assert ((a[k]-y).abs()<=.501*scale+1e-6).all(),k
        m.load_state_dict(a,strict=True)
        with torch.no_grad():
            x,st=m.forward_chunk(torch.zeros(1,45,80),m.init_stream_state(1,'cpu'))
            assert x.shape==(1,8,384) and x.isfinite().all()
        log=dict(state_elements=params,package_bytes=p.stat().st_size,trainable=m.num_params(),config=CFG)
        print(log)
        (D/'pack_test.json').write_text(json.dumps(log,indent=2))
