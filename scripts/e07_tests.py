"""E07 tests against unmodified V5, full-wave features, suffix interventions and ragged tails."""
from e07_eval import *
from src.streaming.live_v5 import CK,TOK,HASH,THASH,sha

def capture(model,x,packet,finish=True,reference=False):
    s=(BeamStream if reference else Stream)(model)
    chunks=[]
    h=model.joiner.encoder_proj.register_forward_pre_hook(lambda m,a:chunks.append(a[0].clone()))
    outputs=[]
    try:
        for a in x.split(packet):outputs.append(s.push(a))
        if finish:
            outputs.append(s.push(x[:0],True))
            try:s.push(x[:0])
            except RuntimeError:pass
            else:raise AssertionError('reopened stream')
    finally:h.remove()
    return outputs,chunks,s

def verify(name):
    m,_=build(name)
    s=Stream(m)
    cutoff=s.need
    rng=torch.Generator().manual_seed(707)
    x=.08*torch.randn(32643,generator=rng)
    a,b,stream=capture(m,x,320)
    if name=='A':
        ref,states,_=capture(m,x,320,reference=True)
        assert ref==a and all(torch.equal(i,j) for i,j in zip(states,b,strict=True))
    for packet in [137,20001,len(x)]:
        y,z,_=capture(m,x,packet)
        assert y[-1]==a[-1]
        for i,j in zip(b,z,strict=True):torch.testing.assert_close(i,j,rtol=0,atol=0)
    assert offline(m,x)==a[-1]
    assert not capture(m,x[:cutoff-1],320,False)[1]
    assert len(capture(m,x[:cutoff],320,False)[1])==1
    impacts=[]
    for j in (0,2):
        end=cutoff+5120*j
        y=x.clone()
        y[end:]*=-.3
        after=capture(m,y,len(y))[1]
        for k in range(j+1):assert torch.equal(b[k],after[k])
        y[end-160:end]*=-.3
        delta=float((capture(m,y,len(y))[1][j]-b[j]).abs().max())
        assert delta>0, (name,j)
        impacts.append(delta)
    for n in [0,399,1679,1680,cutoff-1,cutoff,cutoff+1,cutoff+5119,cutoff+5120,cutoff+5121]:
        z,_,tail=capture(m,x[:n],320)
        if tail.frames:assert z[-1]==offline(m,x[:n]),(name,n)
    assert sha(CK)==HASH and sha(TOK)==THASH
    return dict(name=name,first_samples=cutoff,last10ms_effect=impacts,after_cutoff_effect=0,packet_and_tail_checks=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for name in names:print(json.dumps(verify(name)),flush=True)
