"""Only the approved 250-update two-T4 pilot. Cannot continue past 36450."""
from pathlib import Path
import os,random,time,json,hashlib,math,subprocess
import torch,torch.distributed as dist,numpy as np
import src.training.v5_r1 as engine
from src.training.v5_r1 import batch,losses,commit,save,restore,Tokenizer,TOKEN
from src.training.train_arch import _sync_grads
from src.audio.features import LogMel
from src.data.packed import PackedAudio,feature_lengths
from src.models.zipformer2.scaling import Balancer,Whiten
from scripts.v5_p250_preflight import verify_migration,sha

def digest(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
def gather(x):
    parts=[None,None];dist.all_gather_object(parts,x);return parts
def same(x):
    values=gather(x)
    assert values[0]==values[1],str(values)[:200]
def flat(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])
def memory():
    return [round(fn()/2**20,3) for fn in [torch.cuda.memory_allocated,torch.cuda.memory_reserved,torch.cuda.max_memory_allocated,torch.cuda.max_memory_reserved]]
def optimizer_hash(opt):
    h=hashlib.sha256()
    for st in opt.state_dict()['state'].values():
        for k,v in sorted(st.items()):
            h.update(k.encode())
            if torch.is_tensor(v):
                assert torch.isfinite(v).all()
                h.update(v.cpu().numpy().tobytes())
            else:h.update(str(v).encode())
    return h.hexdigest()
def main():
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==2 and 'T4' in torch.cuda.get_device_name(rank)
    torch.set_num_threads(2);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    dist.init_process_group('nccl')
    root=Path.cwd();out=Path('/kaggle/working')
    engine.OLD=root/'final_u036200.ckpt';engine.INIT=root/'u036200_ctx8.ckpt'
    ds=PackedAudio(root,'pilot');tok=Tokenizer.load(TOKEN)
    assert len(ds.items)==len({r['id'] for r in ds.items})==12000
    parts=engine.initialize(device);m,opt,sched,scaler,state=parts
    migration=verify_migration(*parts,torch.load(engine.OLD,map_location='cpu',weights_only=False))
    for v in m.state_dict().values():dist.broadcast(v,0)
    same((digest(flat(m)),optimizer_hash(opt)))
    f=LogMel().to(device);m.train()
    w=m.decoder.conv.weight
    white=[mod for mod in m.modules() if isinstance(mod,Whiten)]
    bal=[mod for mod in m.modules() if isinstance(mod,Balancer)]
    def adaptive():return [[v.prob for v in white],[vars(v.mem_cutoff).copy() for v in bal]]
    def log(d):
        if rank==0:
            with (out/'pilot.jsonl').open('a') as fp:fp.write(json.dumps(d,allow_nan=False)+'\n')
            if d.get('pilot_step',0)%10==0:print(json.dumps(d),flush=True)
    log(dict(event='start',migration=migration,memory=gather(memory()),optimizer_hash=optimizer_hash(opt)))
    seen=[];total_n=0
    for j in range(250):
        assert state['update']==36200+j and state['cursor']==j
        torch.cuda.synchronize();tic=time.monotonic();torch.cuda.reset_peak_memory_stats()
        m.set_batch_count(state['update']*5)
        local=[];previous=w.detach().clone()
        for micro in range(rank,4,2):
            k=j*4+micro;seed=36200+k
            random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
            ix=list(range(12*k,12*k+12))
            wav,l,y,u,items=batch(ds,ix,tok)
            assert 12*int(l.max())<=72*16000
            x=f(wav.to(device))
            with torch.autocast('cuda'):
                loss,r,c,v=losses(m,x,feature_lengths(l).to(device),y.to(device),u.to(device))
            assert v.tolist()==[not d['rnnt_only'] for d in items]
            assert torch.isfinite(loss) and torch.isfinite(r) and torch.isfinite(c),(j,micro)
            scaler.scale(loss/4).backward()
            local.append([k,ix,int(l.sum()),loss.item(),r.item(),c.item(),int((~v).sum())])
        records=sorted(sum(gather(local),[]));order=sum([a[1] for a in records],[])
        assert order==list(range(j*48,(j+1)*48));seen+=order
        n=sum(a[2] for a in records);seconds=n/16000;total_n+=n
        _sync_grads(m,dist);scaler.unscale_(opt)
        grad=torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        assert torch.isfinite(grad).all(),('AMP gradient overflow',j+1)
        same(digest(grad))
        taps=w.grad[...,:6].detach().float().norm(dim=(0,1)).tolist()
        assert min(taps)>0
        expected=.045*(1+((36200+j)/7500)**2)**(-.25)*(1+(state['hours_seen']/1624)**2)**(-.25)
        assert commit(opt,sched,scaler,state,seconds)
        now=flat(m);lr=opt.param_groups[0]['lr']
        assert torch.isfinite(now).all() and abs(lr-expected)<1e-12
        changed=(w.detach()-previous)[...,:6].norm(dim=(0,1)).tolist()
        assert min(changed)>0
        same((digest(now),lr,scaler.get_scale(),state['update']))
        torch.cuda.synchronize()
        util=None
        if j%10==9:
            util=int(subprocess.check_output(['nvidia-smi','-i',str(rank),'--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
        log(dict(pilot_step=j+1,update=state['update'],loss=sum(a[3] for a in records)/4,rnnt=sum(a[4] for a in records)/4,ctc=sum(a[5] for a in records)/4,
                 seconds=seconds,lr=lr,scale=scaler.get_scale(),grad_norm=grad.norm().item(),tap_grad=taps,tap_change=changed,nonfinite=False,
                 memory=gather(memory()),utilization_sample=gather(util),duration=max(gather(time.monotonic()-tic)),ctc_masked=sum(a[6] for a in records),first_index=order[0],last_index=order[-1]))
        if j in [124,249]:
            state['adaptive_by_rank']=gather(adaptive())
            state['pilot_plan_sha256']='dc4c78edcae97e22239343cb7dfad85fea78795c31d41d17c8143c721c03d416'
            fingerprint=optimizer_hash(opt);same(fingerprint)
            p=(root/'midpoint.ckpt') if j==124 else (out/'model2_v5_p250_u036450.ckpt')
            if not rank:save(p,parts)
            dist.barrier()
            prior=(sched.state_dict(),scaler.state_dict(),lr,state['hours_seen'],adaptive())
            opt.state.clear();state.clear();sched.step_batch(0)
            with torch.no_grad():w.zero_()
            restore(p,parts)
            probs,cuts=state['adaptive_by_rank'][rank]
            for mod,pr in zip(white,probs):mod.prob=pr
            for mod,vals in zip(bal,cuts):vars(mod.mem_cutoff).update(vals)
            assert torch.equal(flat(m),now) and optimizer_hash(opt)==fingerprint
            assert prior==(sched.state_dict(),scaler.state_dict(),opt.param_groups[0]['lr'],state['hours_seen'],adaptive())
            assert state['cursor']==j+1 and state['update']==36201+j and opt.state[w]['step']==36187+j
            same(digest(flat(m)))
            if not rank:log(dict(event='restore',step=j+1,sha256=sha(p),optimizer_hash=fingerprint,optimizer_step=opt.state[w]['step'],sched=sched.state_dict(),scale=scaler.state_dict()))
    assert seen==list(range(12000)) and total_n==sum(d['n'] for d in ds.items)
    log(dict(event='complete',updates=250,unique=len(set(seen)),samples=total_n,final_update=state['update']))
    dist.destroy_process_group()
if __name__=='__main__':main()
