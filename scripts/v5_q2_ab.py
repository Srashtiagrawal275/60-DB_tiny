"""Matched A/B migration check, six isolated updates per arm."""
from src.training.v5_r1 import *
from scripts.v5_q2_inputs import D
from scripts.v5_r1_data import PD,R,metrics
from src.data.packed import PackedAudio,feature_lengths
from src.audio.features import LogMel
import numpy as np,json,gc
torch.set_num_threads(2)
tok=Tokenizer.load(TOKEN); ds=PackedAudio(D,'qual');f=LogMel().cuda()
val=[]
for split,langs in [('v1_val',['hi','hi-en']),('v1_cv27_india_dev',['en'])]:
    dev=PackedAudio(PD,split)
    for lang in langs:
        ix=[i for i,d in enumerate(dev.items) if d['language']==lang and 3<=dev.seconds(i)<=6]
        val.append((dev,random.Random(36200).sample(ix,8)))
def seed(i):
    random.seed(i);torch.manual_seed(i);np.random.seed(i)
@torch.no_grad()
def check(m):
    m.eval();out=[];h=hashlib.sha256()
    for dev,ix in val:
        wav,l,_,_,items=collate(dev,ix,tok);x=f(wav.cuda());fl=feature_lengths(l).cuda()
        enc,T=m.encode(x,fl)
        h.update(m.joint_logits(enc,m.decoder(torch.zeros(len(ix),1,dtype=torch.long,device='cuda'))).cpu().numpy().tobytes())
        for d,y in zip(items,m.greedy_rnnt(x,fl)):
            out.append(dict(id=d['id'],hyp=tok.decode(y),ref=d['text'],lang=d['language']))
    return dict(logits=h.hexdigest(),metrics=metrics(out),ids=[r['id'] for r in out],hyp=[r['hyp'] for r in out])
def run(arm):
    seed(36200);m,opt,sched,scaler,state=initialize('cuda');w=m.decoder.conv.weight
    if arm=='B':opt.state[w]['exp_avg_sq'][...,:6].zero_()
    init=check(m);steps=[]
    for j in range(6):
        seed(36200+j);m.train();m.set_batch_count(state['update']*5)
        wav,l,y,u,items=batch(ds,list(range(6*j,6*j+6)),tok)
        prev=[p.detach().clone() for p in m.parameters()];v=w.detach().clone()
        with torch.autocast('cuda'):
            loss,_,_,_=losses(m,f(wav.cuda()),feature_lengths(l).cuda(),y.cuda(),u.cuda())
        scaler.scale(loss).backward();scaler.unscale_(opt)
        g=torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None]).norm()
        gw=w.grad[...,:6].norm().item()
        assert torch.isfinite(g) and torch.isfinite(loss)
        assert commit(opt,sched,scaler,state,l.sum().item()/16000)
        with torch.no_grad():
            delta=torch.stack([(p-q).norm() for p,q in zip(m.parameters(),prev)]).norm()
            assert torch.isfinite(delta)
            rec=dict(loss=loss.item(),grad=g.item(),tapgrad=gw,delta=delta.item(),tapdelta=(w-v)[...,:6].norm().item(),tapnorm=w[...,:6].norm().item(),peak=w[...,:6].abs().max().item(),lr=opt.param_groups[0]['lr'])
        print(arm,j,rec,flush=True);steps.append(rec)
    return dict(initial=init,steps=steps,final=check(m))
if __name__=='__main__':
    result={}
    for arm in 'AB':
        result[arm]=run(arm);gc.collect();torch.cuda.empty_cache()
        (R/'v5_q2_ab.json').write_text(json.dumps(result,indent=1))
    assert result['A']['initial']==result['B']['initial']
    assert [r['lr'] for r in result['A']['steps']]==[r['lr'] for r in result['B']['steps']]
