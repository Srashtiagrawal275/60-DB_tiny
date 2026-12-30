import sys
from pathlib import Path
home=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(home/'scripts'),str(home),str(Path(sys.prefix)/'live_deps')]
"""E05 paired acoustic transfer. Default is a two-update preflight with no saved weights."""
from e01_eval import *
from e03_stream_beam import BeamState
from e03_holdout import read,samples,inspect
from src.training.v5_r1 import losses
import argparse,time,shutil,math
src=root/'reports/E05'
dest=root/'reports/E10/replay'
pins={'repeat':'9418ea1cc696645323e3301071f830ba0a5f9adc055c660ba13db2785f7948f2',
      'diverse':'0965b526fc9d84d657afc5a8c1dc97451f2591ff5cdbc0e7274481b124a0cb86',
      'reserved':'c3aa150a1b81c213333b4a61621023368705862b6dabf6653f1f385e2411afac'}
def records(name):
    f=src/(name+'.jsonl')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pins[name]
    return list(read(f))
def train(full):
    torch.set_num_threads(1)
    if full:assert (dest.parent/'smoke.json').exists()
    torch.manual_seed(7302)
    assert torch.cuda.mem_get_info()[0]>2000*1024**2 and shutil.disk_usage(root).free>650*1024**2
    arms={k:records(k) for k in ['repeat','diverse']}
    held=records('reserved')
    assert not {r['group'] for r in held}&{r['group'] for a in arms.values() for r in a}
    for a,b in zip(*arms.values(),strict=True):
        assert all(a.get(k)==b.get(k) for k in ('language','step','source','fast','duration_bin','noise','snr'))
    m,tok=load('cuda')
    m.requires_grad_(False)
    layers=torch.nn.ModuleList([m.encoder.encoders[-2],m.encoder.encoders[-1],m.decoder,m.joiner])
    layers.requires_grad_(True)
    # Isolate the paired objective from memory-dependent stochastic gradient modifiers.
    from src.models.zipformer2.scaling import Balancer,Whiten
    for module in list(m.modules()):
        for key,child in list(module.named_children()):
            if isinstance(child,(Balancer,Whiten)):
                setattr(module,key,torch.nn.Identity())
    pristine=deepcopy(m)
    front=LogMel().cuda()
    noises={n:env(n) for n in ['PRESTO','TCAR','OMEETING','DWASHING']}
    pool=list(read(root/'reports/original_pilot.jsonl'))
    rows,wav,sel,test,other=panel()
    # Fixed interfering speech from development speakers outside selection and test.
    skip={rows[i]['group'] for i in sel+test}
    bg=[wav[i] for i,r in enumerate(rows) if r['group'] not in skip]
    assert len(bg)>=8
    def batch(waves,labels):
        f=front(torch.nn.utils.rnn.pad_sequence([torch.from_numpy(x) for x in waves],batch_first=True).cuda())
        fl=feature_lengths(torch.tensor(list(map(len,waves)))).cuda()
        y=[torch.tensor(encode(tok,s)) for s in labels]
        assert all(len(z)>0 and z.min()>=2 for z in y)
        return f,fl,torch.cat(y).cuda(),torch.tensor(list(map(len,y)),device='cuda')
    @torch.no_grad()
    def evaluate(smoke):
        cpu=deepcopy(m).cpu().eval()
        stats=[]
        for noisy in (False,True):
            errors=words=0;nll=[]
            for i in (sel[::12] if smoke else sel):
                x=wav[i]
                if noisy:x=mix(x,np.concatenate([bg[(i+k)%len(bg)] for k in range(4)]),12,i)
                ref=rows[i]['reference']
                b=batch([x],[ref])
                nll.append(float(losses(m,*b)[1]))
                enc,_=m.encode(*b[:2])
                ids=BeamState(cpu).advance(enc.cpu())
                errors+=edit_distance(ref.split(),tok.decode(ids).split())
                words+=len(ref.split())
            stats.append(dict(wer=errors/words,words=words,nll=np.mean(nll)))
        return stats
    assert m.encoder.left_context_frames==(128,) and m.encoder.chunk_size==(16,)
    assert not m.training
    assert len(arms['diverse'])==3072
    for r in arms['diverse']:
        assert r['text']==r['text_orig'] and inspect(r)['digest']==r['digest']
    assert not {rows[i]['group'] for i in sel} & {r['group'] for r in arms['diverse']+held}
    base=evaluate(not full)
    print('base',base,flush=True)
    if full:assert base==json.loads((src/'trained.json').read_text())['base']
    reports={}
    import random
    rng=random.Random(1050)
    schedule=[]
    for _ in range(64):
        block=[16,32,64,-1]
        rng.shuffle(block)
        schedule.extend(block)
    for name in (['dynamic'] if full else ['control','dynamic']):
        plan=arms['diverse']
        torch.manual_seed(7302)
        np.random.seed(7302)
        import random
        random.seed(7302)
        # Balancer and Whiten keep adaptation state outside state_dict.
        m=deepcopy(pristine)
        layers=torch.nn.ModuleList([m.encoder.encoders[-2],m.encoder.encoders[-1],m.decoder,m.joiner])
        opt=torch.optim.AdamW(layers.parameters(),lr=2e-5,weight_decay=0.)
        history=[];running=[];start=time.monotonic()
        steps=range(1,257) if full else [1,2,3,4]
        saved=sorted(dest.glob('resume*.pt'))
        if saved:
            state=torch.load(saved[-1],map_location='cuda')
            layers.load_state_dict(state['layers'])
            opt.load_state_dict(state['opt'])
            history=state['history'];running=state['running']
            steps=range(state['step']+1,257)
            print('resume',steps,flush=True)
        for step in steps:
            cs=16 if name=='control' else schedule[step-1]
            m.encoder.chunk_size=(cs,)
            assert m.encoder.get_chunk_info()==(cs,128//cs if cs>0 else -1)
            lr=2e-5*min(1,step/16)*(.25+.75*(1+math.cos(math.pi*max(0,step-16)/240))/2)
            opt.param_groups[0]['lr']=lr
            torch.manual_seed(7302+step)
            random.seed(7302+step)
            opt.zero_grad()
            block=plan[(step-1)*12:step*12]
            assert all(r['step']==step for r in block)
            # Interleave languages, four microbatches of three.
            for k in range(4):
                waves=[];labels=[]
                for j in range(k,12,4):
                    r=block[j]
                    assert inspect(r)['digest']==r['digest'] and r['text']==r['text_orig']
                    x=samples(r).astype('float32')/32768
                    if 'noise' in r:
                        n=step*12+j
                        if r['noise']=='speech':
                            pieces=[]
                            for d in range(12):
                                z=pool[(n+d)%len(pool)]
                                if z['group'] not in (r['group'],arms['repeat'][(step-1)*12+j]['group'],arms['diverse'][(step-1)*12+j]['group']):
                                    pieces.append(samples(z).astype('float32')/32768)
                                if len(pieces)==4:break
                            noise=np.concatenate(pieces)
                        else:noise=noises[r['noise']]
                        x=mix(x,noise,r['snr'],n)
                    waves.append(x);labels.append(r['text'])
                value,rnnt,ctc,valid=losses(m,*batch(waves,labels))
                (value/4).backward()
                if not torch.isfinite(value) or not torch.isfinite(torch.stack([q.grad.norm() for q in layers.parameters() if q.grad is not None])).all():
                    print('nonfinite',step,k,cs,float(rnnt),float(ctc),flush=True)
                    torch.save(dict(layers=layers.state_dict(),opt=opt.state_dict(),step=step-1,history=history,running=running[:len(running)-k]),dest/f'resume{step-1:03}.pt')
                    opt.zero_grad()
                    with torch.autograd.detect_anomaly():
                        v,*_=losses(m,*batch(waves,labels))
                        (v/4).backward()
                    raise ValueError('retry was finite')
                running.append([float(rnnt),float(ctc)])
            norm=torch.nn.utils.clip_grad_norm_(layers.parameters(),1,error_if_nonfinite=True)
            assert norm>0
            opt.step()
            m.encoder.chunk_size=(16,)
            if step%16==0 and step%64:
                torch.save(dict(layers=layers.state_dict(),opt=opt.state_dict(),step=step,history=history,running=running),dest/f'resume{step:03}.pt')
            if full and step%16==0:print('progress',step,time.monotonic()-start,flush=True)
            if full and step%64:continue
            score=evaluate(False) if full else None
            rec=dict(chunk=cs,step=step,train=np.mean(running,axis=0).tolist(),val=score,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),norm=float(norm))
            print(name,rec,flush=True)
            if not full and name=='control' and step==1:
                old=json.loads((src/'smoke.json').read_text())['arms']['diverse'][0]
                print('control trace',old,flush=True)
                assert np.allclose(rec['train'],old['train'],rtol=1e-4) and np.isclose(rec['norm'],old['norm'],rtol=1e-4)
            history.append(rec);running=[]
            if full:
                with (dest/f'{name}_{step}.pt').open('xb') as f:torch.save(layers.state_dict(),f)
                (dest/f'{name}_{step}.json').write_text(json.dumps(rec))
                torch.save(dict(layers=layers.state_dict(),opt=opt.state_dict(),step=step,history=history,running=running),dest/f'resume{step:03}.pt')
        if full:
            eligible=[h for h in history if h['val'][0]['wer']<=base[0]['wer']+.005]
            best=min(eligible,key=lambda h:sum(x['wer'] for x in h['val'])) if eligible else None
            if best and sum(x['wer'] for x in best['val'])>=sum(x['wer'] for x in base):best=None
            reports[name]=dict(history=history,selected=best['step'] if best else 0)
        else:reports[name]=history
    with (dest/('trained.json' if full else 'smoke.json')).open('x' if full else 'w') as f:json.dump(dict(base=base,arms=reports,schedule=schedule),f,indent=2)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    train(parser.parse_args().train)






