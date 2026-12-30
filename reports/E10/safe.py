"""Process-local backward safety for E10. Keep exact V5 forward values."""
import retry as r
import torch
from src.models.zipformer2 import scaling
def guard(original,offset,bias):
    def safe(x):
        if not x.requires_grad:return original(x)
        z=x-offset
        bad=z.detach().exp().isinf()
        pruned=z.masked_fill(bad,0.)
        result=torch.where(bad,z,(1.+pruned.exp()).log())-0.08*x-bias
        if bad.any():
            assert torch.equal(result.detach(),original(x.detach()))
            print('overflow guarded',offset,int(bad.sum()),float(z.max()),flush=True)
        return result
    return safe
def install():
    for key,offset,bias in [('SwooshLForward',4.,.035),('SwooshRForward',1.,.313261687)]:
        fn=getattr(scaling,key)
        safe=guard(fn,offset,bias)
        x=torch.linspace(-120,120,24001,device='cuda',requires_grad=True)
        a,b=fn(x),safe(x)
        assert torch.equal(a,b)
        g,h=[torch.autograd.grad(o.sum(),x)[0] for o in (a,b)]
        ok=g.isfinite()
        assert not ok.all() and h.isfinite().all() and torch.equal(g[ok],h[ok])
        print(key,'identical values and finite derivatives, protected',int((~ok).sum()),flush=True)
        setattr(scaling,key,safe)
if __name__=='__main__':
    install()
    r.train(True)
