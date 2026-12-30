"""Local preflight only. Fine-tuning runs exclusively on Kaggle."""
import argparse, hashlib,json,random,tempfile
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from src.training import v5_r1 as eng
from src.audio.features import LogMel
from src.data.packed import PackedAudio,feature_lengths
from scripts.v5_p250_preflight import verify_migration
from src.models.zipformer2.scaling import Balancer,Whiten
from scripts.v5_r1_data import target

base=Path('hf_access_test/finetune_v1')
report=Path('reports/phase1')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def weights(m):
    return hashlib.sha256(torch.cat([v.detach().reshape(-1).cpu() for v in m.parameters()]).numpy().tobytes()).hexdigest()
def check(ds,tok):
    full=PackedAudio(base,'full')
    ids=set();sizes={}
    for i,d in enumerate(full.items):
        assert d['id'] not in ids and not d['rnnt_only']
        ids.add(d['id'])
        path=d['pcm_set']+'.pcm'
        if path not in sizes:sizes[path]=Path(path).stat().st_size//2
        assert 0<=d['offset']<d['offset']+d['n']<=sizes[path]
        t=target(d);seq=tok.encode(t)
        assert seq and min(seq)>1 and tok.decode(seq)==t
    assert len(ids)==176975
    for i in [0,len(full)//2,len(full)-1]:assert len(full.wav(i))==full.items[i]['n']
    assert len(ds)==7200 and len({d['id'] for d in ds.items})==7200
    for i in range(0,len(ds),48):
        assert Counter(d['language'] for d in ds.items[i:i+48])=={'en':16,'hi':16,'hi-en':16}
    for i in range(0,len(ds),4):
        x,l,y,u,items=eng.batch(ds,list(range(i,i+4)),tok)
        assert x.numel()<=72*16000 and min(y.tolist())>=2
        for j,d in enumerate(items):
            raw=(x[j,:int(l[j])].numpy()*32768).astype('<i2')
            assert d['id'] in ids and hashlib.blake2b(raw,digest_size=16).hexdigest()==d['digest']
    print('loader passed',flush=True)

def snapshot(parts,p,plan):
    m,_,_,_,state=parts
    state.update(plan=plan,whiten=[b.prob for b in m.modules() if isinstance(b,Whiten)],
                 balancer=[vars(b.mem_cutoff).copy() for b in m.modules() if isinstance(b,Balancer)])
    eng.save(p,parts)
def reload(parts,p,plan):
    eng.restore(p,parts)
    m,_,_,_,state=parts
    assert state['plan']==plan and state['update']==36200+state['cursor']
    for b,v in zip((b for b in m.modules() if isinstance(b,Whiten)),state['whiten'],strict=True):b.prob=v
    for b,v in zip((b for b in m.modules() if isinstance(b,Balancer)),state['balancer'],strict=True):vars(b.mem_cutoff).update(v)

def intermediate(parts,plan):
    state=parts[-1]
    step=state['cursor']
    assert state['update']==36200+step
    folder=Path('/kaggle/working')
    final=folder/f'pilot_step_{step}.ckpt'
    if final.exists():raise FileExistsError(final)
    temp=final.with_suffix('.partial')
    snapshot(parts,temp,plan)
    digest=sha(temp)
    temp.rename(final)
    with (folder/'checkpoint_index.jsonl').open('a') as f:
        print(json.dumps(dict(step=step,update=state['update'],file=final.name,sha256=digest,plan=plan)),file=f,flush=True)
    print('CHECKPOINT',digest,state['update'],state['hours_seen'],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train-to',type=int,choices=[50,100,150])
    args=parser.parse_args()
    if args.train_to is not None and not Path('/kaggle/working').is_dir():
        parser.error('Fine-tuning is Kaggle-only. Use no arguments for the local preflight.')
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(2)
    info=json.loads((report/'prepared_v1.json').read_text())
    for name,h in info['hashes'].items():assert sha(base/name)==h
    plan=sha(report/'prepared_v1.json')
    ds=PackedAudio(base,'pilot');tok=eng.Tokenizer.load(eng.TOKEN)
    if args.train_to is None:check(ds,tok)
    parts=eng.initialize('cuda')
    verify_migration(*parts,torch.load(eng.OLD,map_location='cpu',weights_only=False))
    m,opt,sched,scaler,state=parts
    torch.manual_seed(36200)
    front=LogMel().cuda()
    def micro(k):
        seed=36200+k
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        x,l,y,u,_=eng.batch(ds,list(range(4*k,4*k+4)),tok)
        f=front(x.cuda())
        with torch.autocast('cuda'):
            loss,r,c,valid=eng.losses(m,f,feature_lengths(l).cuda(),y.cuda(),u.cuda())
        assert valid.all() and torch.isfinite(loss)
        return loss,float(l.sum())/16000
    path=report/'pilot_preflight.json'
    if args.train_to is None:
        orig=weights(m)
        with tempfile.TemporaryDirectory(dir=base) as temp:
            p=Path(temp)/'check.ckpt'
            snapshot(parts,p,plan);reload(parts,p,plan)
        assert orig==weights(m)
        m.train();m.set_batch_count(36200*5)
        probes={0,1799}
        for metric in [lambda d:d['n'],lambda d:d['n']*len(d['text_norm'])]:
            probes.add(max(range(1800),key=lambda k:max(map(metric,ds.items[k*4:k*4+4]))))
        for k in sorted(probes):
            loss,_=micro(k);(loss/12).backward()
            assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            opt.zero_grad(set_to_none=True)
        for k in range(12):
            loss,_=micro(k)
            scaler.scale(loss/12).backward()
        scaler.unscale_(opt)
        grad_norm=torch.linalg.vector_norm(torch.cat([v.grad.flatten() for v in m.parameters() if v.grad is not None]))
        assert torch.isfinite(grad_norm) and grad_norm>0
        opt.zero_grad(set_to_none=True)
        assert orig==weights(m) and state['update']==36200
        result=dict(plan=plan,scaled_micros=12,grad_norm=float(grad_norm),loader_batches=1800,probe_batches=sorted(probes),optimizer_steps=0,peak_mib=torch.cuda.max_memory_allocated()/2**20,weights_unchanged=True)
        path.write_text(json.dumps(result,indent=2));print(result)
        return
    pre=json.loads(path.read_text())
    assert pre['plan']==plan and pre['scaled_micros']==12
    stop=args.train_to
    dest=base/f'pilot_step_{stop}.ckpt'
    if dest.exists():raise FileExistsError(dest)
    if stop>50:reload(parts,base/f'pilot_step_{stop-50}.ckpt',plan)
    assert state['cursor']==stop-50
    m.train()
    for j in range(stop-50,stop):
        m.set_batch_count(state['update']*5);sec=0;total=0
        for k in range(j*12,j*12+12):
            loss,duration=micro(k)
            scaler.scale(loss/12).backward();sec+=duration;total+=float(loss)/12
        scaler.unscale_(opt)
        if not eng.commit(opt,sched,scaler,state,sec):raise RuntimeError('AMP overflow, checkpoint not promoted')
        print(state['update'],total,sec,flush=True)
        if (j+1)%10==0 and j+1<stop:intermediate(parts,plan)
    snapshot(parts,dest,plan)
if __name__=='__main__':main()
