"""Hard limit: two qualification updates over 96 unique examples, no training loop."""
from pathlib import Path
import os,random,json,hashlib,sys,math
import torch,torch.distributed as dist,numpy as np
import src.training.v5_r1 as engine
from src.training.v5_r1 import batch,losses,commit,save,restore,Tokenizer,TOKEN
from src.training.train_arch import _sync_grads
from src.audio.features import LogMel
from src.data.packed import PackedAudio,feature_lengths

def main():
    world=int(os.getenv('WORLD_SIZE','1'));rank=int(os.getenv('LOCAL_RANK','0'))
    assert world in (1,2)
    torch.set_num_threads(2);torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    if world==2:
        assert torch.cuda.device_count()==2 and 'T4' in torch.cuda.get_device_name(rank)
        dist.init_process_group('nccl')
    def gather(a):
        if world==1:return [a]
        vals=[None]*world;dist.all_gather_object(vals,a);return vals
    def flat(m):
        return torch.cat([p.detach().flatten() for p in m.parameters()])
    def digest(x):
        return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
    root=Path(os.environ.get('QINPUT','.'))
    if (root/'final_u036200.ckpt').exists():
        engine.OLD=root/'final_u036200.ckpt';engine.INIT=root/'u036200_ctx8.ckpt'
    ds=PackedAudio(root,'qual');tok=Tokenizer.load(TOKEN)
    assert len(ds.items)==len({d['id'] for d in ds.items})==96
    parts=engine.initialize(device);m,opt,sched,scaler,state=parts
    f=LogMel().to(device)
    if world==2:
        for v in m.state_dict().values():dist.broadcast(v,0)
    initial=flat(m)
    assert len(set(gather(digest(initial))))==1
    # Whiten.prob is adaptive Python state. A physical rank sees only its own
    # microbatches. Mirror that history and accumulation order on a single T4.
    from src.models.zipformer2.scaling import Whiten
    whiten=[v for v in m.modules() if isinstance(v,Whiten)]
    assert whiten
    state['whitening']=[[v.prob for v in whiten] for _ in range(2)]
    # Observe native adaptive regularization on the two physical ranks.
    # Replay scalar telemetry only, never activations, gradients or parameters.
    from src.models.zipformer2.scaling import Balancer
    bal=[v for v in m.modules() if isinstance(v,Balancer)]
    assert bal
    state['cutoffs']=[[vars(v.mem_cutoff).copy() for v in bal] for _ in range(2)]
    telemetry={} if world==2 else json.loads(Path('telemetry.json').read_text())
    class Observer:
        def __init__(self,est):self.est=est
        def __call__(self,actual):

            if world==2:
                trace.append(actual)
                return self.est(actual)
            recorded=next(feed)
            trace.append(recorded)
            return self.est(recorded)
    for v in bal:v.mem_cutoff=Observer(v.mem_cutoff)
    results=[];seen=[]
    for j in range(2):
        assert state['cursor']==j and state['update']==36200+j
        torch.cuda.reset_peak_memory_stats()
        m.train();m.set_batch_count(state['update']*5)
        local=[]
        for micro in ([0,2,1,3] if world==1 else range(rank,4,world)):
            lane=micro%2
            for v,prob in zip(whiten,state['whitening'][lane]):v.prob=prob
            if world==1 and micro==1:
                first=[p.grad for p in m.parameters()]
                opt.zero_grad(set_to_none=True)
            k=4*j+micro;seed=36200+k
            random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
            ix=list(range(12*k,12*k+12))
            trace=[]
            if world==1:feed=iter(telemetry[str(k)])
            for v,values in zip(bal,state['cutoffs'][lane]):vars(v.mem_cutoff.est).update(values)
            wav,l,y,u,items=batch(ds,ix,tok)
            x=f(wav.to(device))
            with torch.autocast('cuda'):
                loss,r,c,v=losses(m,x,feature_lengths(l).to(device),y.to(device),u.to(device))
            assert torch.isfinite(loss)
            scaler.scale(loss/4).backward()
            state['whitening'][lane]=[v.prob for v in whiten]
            state['cutoffs'][lane]=[vars(v.mem_cutoff.est).copy() for v in bal]
            assert len(trace)>0
            if world==2:telemetry[str(k)]=trace
            else:assert trace==telemetry[str(k)]
            local.append([micro,ix,int(l.sum()),loss.item(),int(v.sum())])
        if world==1:
            for p,g in zip(m.parameters(),first):
                if g is not None:
                    if p.grad is None:p.grad=g
                    else:p.grad.add_(g)
            del first
        records=sorted(sum(gather(local),[]))
        order=sum([a[1] for a in records],[])
        assert order==list(range(j*48,(j+1)*48));seen+=order
        seconds=sum(a[2] for a in records)/16000
        if world==2:_sync_grads(m,dist)
        scaler.unscale_(opt)
        grad=torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        assert torch.isfinite(grad).all() and len(set(gather(digest(grad))))==1
        assert commit(opt,sched,scaler,state,seconds)
        now=flat(m);lr=opt.param_groups[0]['lr']
        assert torch.isfinite(now).all() and len(set(gather((digest(now),lr,scaler.get_scale()))))==1
        info=dict(world=world,update=state['update'],seconds=seconds,clips=len(order),lr=lr,scale=scaler.get_scale(),
                  mean_loss=sum(x[3] for x in records)/4,gradient_norm=grad.norm().item(),delta_norm=(now-initial).norm().item(),
                  memory=gather([torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]))
        info['whitening_counts']=gather([sum(a!=v.max_prob for a,v in zip(probs,whiten)) for probs in state['whitening']])
        if not rank:
            if world==2:
                torch.save((now.cpu(),grad.cpu()),f'ref{j}.pt')
            else:
                a,b=torch.load(f'ref{j}.pt',map_location='cpu',weights_only=True)
                ref=json.loads(Path('result2.json').read_text())[j]
                assert lr==ref['lr'] and seconds==ref['seconds']
                info.update(relative_update_error=float((now.cpu()-a).norm()/info['delta_norm']),
                            relative_grad_error=float((grad.cpu()-b).norm()/b.norm()),
                            loss_diff=abs(info['mean_loss']-ref['mean_loss']))
            print(info,flush=True)
        results.append(info)
        if j==0:
            p=Path(f'resume{world}-{rank}.ckpt')
            save(p,parts)
            # Destroy the in-memory state before reloading, including optimizer moments.
            opt.state.clear();state.clear();sched.step_batch(0)
            with torch.no_grad():m.decoder.conv.weight.zero_()
            for v in whiten:v.prob=v.max_prob
            restore(p,parts)
            assert torch.equal(flat(m),now) and len(opt.state)==83 and sched.batch==36200
            p.unlink()
    assert seen==list(range(96))
    if world==2:
        combined={k:v for piece in gather(telemetry) for k,v in piece.items()}
        assert len(combined)==8
        if not rank:Path('telemetry.json').write_text(json.dumps(combined))
    if not rank:Path(f'result{world}.json').write_text(json.dumps(results,indent=2))
    if world==2:dist.destroy_process_group()
if __name__=='__main__':main()
