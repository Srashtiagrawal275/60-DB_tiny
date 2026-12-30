"""V5 r1 continuation primitives. No automatic training or writes to source files."""
import hashlib, random
from pathlib import Path
import torch
import torch.nn.functional as F
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.models.zipformer2.optim import ScaledAdam, Eden
from src.data.packed import collate
from scripts.v5_r1_data import ROOT, target, TOKEN, Tokenizer

INIT=ROOT/'experiments/v5/init/u036200_ctx8.ckpt'
OLD=Path('C:/STT-60db-data-c/checkpoints/v4_full_run1/final_u036200.ckpt')
K='decoder.conv.weight'
def checked(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Unexpected checkpoint {path}')
    return torch.load(path,map_location='cpu',weights_only=False)

def initialize(device):
    new=checked(INIT,'6cc41297297801ce9b9dd7b70caddfd75a38ce2c6414a12e48784a8cdef56614')
    old=checked(OLD,new['meta']['widened_from']['sha256'])
    assert old['state']['update']==new['state']['update']==36200
    assert Tokenizer.load(TOKEN).record()['sha256_itos']==old['tokenizer']['sha256_itos']==new['tokenizer']['sha256_itos']
    def build(c):
        model=Zipformer2Transducer(80,101,**c['meta']['preset'])
        model.load_state_dict(c['model'],strict=True)
        return model
    m=build(new); before=build(old)
    assert list(dict(before.named_parameters()))==list(dict(m.named_parameters()))
    for name,v in new['model'].items():
        ref=old['model'][name]
        assert torch.equal(v,F.pad(ref,(6,0)) if name==K else ref),name
    # The first parameter of each dtype/shape bucket owns its stacked state.
    def groups(model):
        by={}
        for name,p in model.named_parameters():
            by.setdefault((p.dtype,*p.shape),[]).append(name)
        return sorted(by.values())
    assert groups(before)==groups(m) and [K] in groups(m)
    cfg=old['meta']['config']
    assert (cfg['base_lr'],cfg['lr_batches'],cfg['lr_epochs'],cfg['lr_epoch_hours'])==(.045,7500,3.5,464)
    m.to(device)
    opt=ScaledAdam(m.named_parameters(),lr=cfg['base_lr'],clipping_scale=2.)
    sched=Eden(opt,7500,3.5,warmup_batches=500)
    opt.load_state_dict(old['opt'])
    sched.load_state_dict(old['sched'])
    assert abs(sched.get_lr()[0]-opt.param_groups[0]['lr'])<1e-12
    scaler=torch.cuda.amp.GradScaler(enabled=True)
    scaler.load_state_dict(old['scaler'])
    w=m.decoder.conv.weight
    st=opt.state[w]
    assert set(st)=={'step','delta','exp_avg_sq','param_rms','scale_grads','scale_exp_avg_sq'}
    for key in ['delta','exp_avg_sq']:
        v=st[key]
        assert v.shape==(1,256,4,2)
        # Mature shared step: seed new variance from the trained pair, not a cold zero.
        prior=torch.zeros_like(v[...,:1]) if key=='delta' else v.mean(-1,keepdim=True)
        st[key]=torch.cat((prior.expand(-1,-1,-1,6),v),-1)
        assert torch.equal(st[key][...,6:],v)
    st['param_rms'].fill_(w.detach().square().mean().sqrt())
    for names in groups(m):
        p=dict(m.named_parameters())[names[0]]
        assert opt.state[p]['exp_avg_sq'].shape==(len(names),*p.shape)
    progress=dict(update=36200,hours_seen=old['state']['hours_seen'],cursor=0)
    return m,opt,sched,scaler,progress

class NormalizedView:
    """Only presents verified normalized text to the existing collator."""
    def __init__(self,ds):
        self.wav=ds.wav
        self.items=self
        self.ds=ds
    def __getitem__(self,i):
        d=self.ds.items[i]
        return dict(d,text=target(d))

def batch(ds,indices,tok):
    return collate(NormalizedView(ds),indices,tok)

def losses(m,feats,fl,y,u):
    import torchaudio
    enc,T=m.encode(feats,fl)
    labels=y.split(u.tolist())
    minimum=u+u.new_tensor([int((z[1:]==z[:-1]).sum()) for z in labels])
    valid=T>=minimum
    if (u<=0).any() or (T<=0).any() or (y<2).any():
        raise ValueError('Invalid V5 target or audio')
    padded=torch.nn.utils.rnn.pad_sequence(labels,batch_first=True)
    dec=m.decoder(F.pad(padded,(1,0),value=0))
    logits=m.joint_logits(enc,dec)
    rnnt=torchaudio.functional.rnnt_loss(logits,padded.int(),T.int(),u.int(),blank=0,reduction='sum')/u.sum()
    if valid.any():
        lp=m.ctc_out(enc[valid]).float().log_softmax(-1).transpose(0,1)
        ctc=F.ctc_loss(lp,padded[valid],T[valid],u[valid],blank=0,reduction='sum',zero_infinity=False)/u[valid].sum()
    else:
        ctc=enc.new_zeros((),dtype=torch.float32)
    return rnnt+.3*ctc,rnnt,ctc,valid

def commit(opt,sched,scaler,state,seconds):
    # Eden uses completed progress, independent of the next batch's padding.
    sched.step_batch(state['update'])
    sched.step_epoch(state['hours_seen']/464)
    scale=scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    if scaler.get_scale()<scale:
        return False  # replay same batch, no progress credit
    state['hours_seen']+=seconds/3600
    state['update']+=1
    state['cursor']+=1
    return True

def save(path,parts):
    m,opt,sched,scaler,state=parts
    with open(path,'xb') as f:
        torch.save(dict(version='v5-r1',model=m.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                        scaler=scaler.state_dict(),state=state,rng=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state(),python=random.getstate()),f)

def restore(path,parts):
    m,opt,sched,scaler,state=parts
    c=torch.load(path,map_location='cpu',weights_only=False)
    assert c['version']=='v5-r1'
    m.load_state_dict(c['model'],strict=True)
    opt.load_state_dict(c['opt']);sched.load_state_dict(c['sched']);scaler.load_state_dict(c['scaler'])
    state.clear();state.update(c['state'])
    torch.set_rng_state(c['rng']);torch.cuda.set_rng_state(c['gpu']);random.setstate(c['python'])
