"""Bounded r1 test only. All checkpoints are temporary."""
from src.training.v5_r1 import *
from scripts.v5_r1_data import TRAIN,PD,R,rows,reason
from src.data.packed import PackedAudio,feature_lengths
from src.audio.features import LogMel
import tempfile,json,random,sys
from collections import Counter

def main():
    torch.set_num_threads(2);torch.manual_seed(311);random.seed(311)
    parts=initialize('cuda')
    m,opt,sched,scaler,state=parts
    print('start',state,opt.state[m.decoder.conv.weight]['step'],scaler.get_scale(),flush=True)
    tok=Tokenizer.load(TOKEN);f=LogMel().cuda()
    ds=PackedAudio(PD,'v1_val');ds.items=[]
    pools={'target_gt_T':[],'repeat_gap':[],'hi':[],'hi-en':[],'en':[]}
    for d in rows(TRAIN):
        l=d['language'];sec=d['n']/16000
        T=(((d['n']-400)//160+1-7)//2+1)//2
        why=reason(tok.encode(d['text_norm']),T)[-1]
        if why!='feasible' and not pools[why] and sec<5:key=why
        elif why=='feasible' and 5.7<=sec<=6 and len(pools[l])<4:key=l
        else:continue
        pools[key].append(len(ds.items));ds.items.append(d)
    big=sum([pools[k] for k in ['hi','hi-en','en']],[])
    assert len(big)==12
    bad=pools['target_gt_T']+pools['repeat_gap']
    assert len(bad)==2
    assert all(p.requires_grad for p in m.parameters())
    assert {id(p) for p in m.parameters()}=={id(p) for g in opt.param_groups for p in g['params']}
    touched=set();live=set()
    def step(ix):
        torch.cuda.reset_peak_memory_stats()
        wav,l,y,u,_=batch(ds,ix,tok);secs=l.sum().item()/16000
        m.train();m.set_batch_count(state['update']*5)
        fe=f(wav.cuda());fl=feature_lengths(l).cuda()
        prev={k:p.detach().cpu().clone() for k,p in m.named_parameters()}
        for retry in range(10):
            with torch.autocast('cuda'):
                loss,r,c,valid=losses(m,fe,fl,y.cuda(),u.cuda())
            assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            active=[k for k,p in m.named_parameters() if p.grad is not None]
            finite=all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            lr_step=state['update'];hours=state['hours_seen']
            if commit(opt,sched,scaler,state,secs):
                assert finite
                live.update(active)
                break
            print('AMP retry',retry,scaler.get_scale(),flush=True)
            assert state['update']==lr_step and state['hours_seen']==hours
        else:raise RuntimeError('overflow')
        lr=opt.param_groups[0]['lr']
        assert abs(lr-.045*(1+(lr_step/7500)**2)**(-.25)*(1+(hours/464/3.5)**2)**(-.25))<1e-12
        for k,p in m.named_parameters():
            assert torch.isfinite(p).all()
            if not torch.equal(p.detach().cpu(),prev[k]):touched.add(k)
        print('step',state['update'],lr,secs,'loss',loss.item(),r.item(),c.item(),'valid',valid.tolist(),'peak MiB',torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20,'taps',int((m.decoder.conv.weight.detach().cpu()[...,:6]!=prev[K][...,:6]).sum()),flush=True)
        return loss.item(),lr,valid.tolist()
    assert step(bad+big[:1])[2]==[False,False,True]
    assert step(bad)[2]==[False,False]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'trial.ckpt';save(path,parts)
        a=step(big[:3]);ref={k:p.detach().cpu().clone() for k,p in m.named_parameters()}
        restore(path,parts);b=step(big[:3])
        diff=max((p.detach().cpu()-ref[k]).abs().max().item() for k,p in m.named_parameters())
        print('replay',diff,a,b,flush=True)
        assert a[1:]==b[1:] and diff<1e-5
    step(big[:6]);step(big)
    print('params',len(touched),len(live),'untouched active',sorted(live-touched),'unused',set(dict(m.named_parameters()))-live)
    print('end',state,scaler.get_scale(),len(opt.state))
if __name__=='__main__':main()
