"""Identical 50-step Kaggle arms. Local code can only check restoration."""
from pathlib import Path
import hashlib,random,json,sys,time
import numpy as np
import torch
from src.training import v5_r1 as eng
from src.data.packed import PackedAudio,feature_lengths
from src.audio.features import LogMel
from src.models.zipformer2.scaling import Balancer,Whiten
from scripts.v5_p250_device import optimizer_hash
parent_sha='d0e17d3f7ac8fd12dad9e0f45bff83e3074954db2ee427aa52b3d20f0ceda497'
opt_sha='b95ab7d339d76f8775bfde0020e22735be3b4a9733afb1236a2acbf8ce64ea41'
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def adaptive(m):
    return [b for b in m.modules() if isinstance(b,Whiten)],[b for b in m.modules() if isinstance(b,Balancer)]
def resume(parent):
    torch.set_num_threads(2)
    assert digest(parent)==parent_sha
    parts=eng.initialize('cuda')
    m,opt,sched,scaler,state=parts
    ck=torch.load(parent,map_location='cpu',weights_only=False)
    assert ck['version']=='v5-r1'
    m.load_state_dict(ck['model'],strict=True)
    opt.load_state_dict(ck['opt']);sched.load_state_dict(ck['sched']);scaler.load_state_dict(ck['scaler'])
    state.clear();state.update(ck['state'])
    # New matched experiment. Identical RNG seeds on both arms, independent of CUDA RNG formats.
    random.seed(36450);torch.manual_seed(36450);np.random.seed(36450)
    assert state['update']==36450 and state['cursor']==250 and sched.state_dict()['batch']==36449
    assert optimizer_hash(opt)==opt_sha and scaler.get_scale()==65536
    white,bal=adaptive(m)
    probs,cuts=state['adaptive_by_rank'][0]
    for b,x in zip(white,probs,strict=True):b.prob=x
    for b,x in zip(bal,cuts,strict=True):vars(b.mem_cutoff).update(x)
    print('Restored',state['update'],state['hours_seen'],opt.param_groups[0]['lr'],flush=True)
    return parts
def run(arm):
    out=Path('/kaggle/working')
    if not out.is_dir() or arm not in ('clean','noise') or not __debug__:raise RuntimeError('Private Kaggle only')
    eng.OLD=Path('final_u036200.ckpt');eng.INIT=Path('u036200_ctx8.ckpt')
    parts=resume(Path('parent.ckpt'))
    m,opt,sched,scaler,state=parts
    state.update(arm=arm,parent_sha=parent_sha,matched_sha=Path('input.sha').read_text(),branch_step=0)
    ds=PackedAudio(Path.cwd(),arm);tok=eng.Tokenizer.load(eng.TOKEN)
    assert len(ds)==2400
    front=LogMel().cuda();m.train()
    white,bal=adaptive(m)
    for j in range(50):
        t=time.monotonic();sec=0;total=0
        assert state['update']==36450+j
        m.set_batch_count(state['update']*5)
        for k in range(12):
            seed=36450+12*j+k
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            start=j*48+k*4
            x,l,y,u,_=eng.batch(ds,list(range(start,start+4)),tok)
            assert x.numel()<=72*16000
            f=front(x.cuda())
            with torch.autocast('cuda'):
                loss,r,c,valid=eng.losses(m,f,feature_lengths(l).cuda(),y.cuda(),u.cuda())
            assert valid.all() and torch.isfinite(loss)
            scaler.scale(loss/12).backward()
            sec+=float(l.sum())/16000;total+=float(loss)/12
        scaler.unscale_(opt)
        if not eng.commit(opt,sched,scaler,state,sec):raise RuntimeError('gradient overflow')
        state['branch_step']=j+1
        item=dict(arm=arm,step=j+1,update=state['update'],loss=total,seconds=sec,lr=opt.param_groups[0]['lr'],scale=scaler.get_scale(),elapsed=time.monotonic()-t)
        with (out/(arm+'.jsonl')).open('a') as f:print(json.dumps(item),file=f)
        print(item,flush=True)
        if (j+1)%10==0:
            state['adaptive_by_rank']=[([b.prob for b in white],[vars(b.mem_cutoff).copy() for b in bal])]
            dest=out/f"{arm}_{state['update']}.ckpt"
            if dest.exists():raise FileExistsError(dest)
            tmp=dest.with_suffix('.part')
            oh=optimizer_hash(opt)
            eng.save(tmp,parts)
            eng.restore(tmp,parts)
            assert optimizer_hash(opt)==oh and state['branch_step']==j+1
            tmp.rename(dest)
            rec=dict(file=dest.name,arm=arm,step=j+1,update=state['update'],sha256=digest(dest),optimizer=oh)
            with (out/(arm+'_index.jsonl')).open('a') as f:print(json.dumps(rec),file=f)
            print('SAVED',rec,flush=True)
if __name__=='__main__':run(sys.argv[1])
