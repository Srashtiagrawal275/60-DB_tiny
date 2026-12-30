"""E04 matched predictor/joiner continuation. Supplied labels always positive, never pseudo-labels."""
from e01_eval import *
from e04_manifest import dest
import torchaudio,math,time,shutil
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
def prepare(batch):
    enc=pad_sequence([r[0] for r in batch],batch_first=True).cuda()
    lens=torch.tensor([len(r[0]) for r in batch],device='cuda',dtype=torch.int32)
    return enc,lens
def nll(m,enc,lens,labels):
    padded=pad_sequence([torch.tensor(y) for y in labels],batch_first=True).cuda()
    u=torch.tensor(list(map(len,labels)),device='cuda',dtype=torch.int32)
    logits=m.joint_logits(enc,m.decoder(F.pad(padded,(1,0),value=0)))
    return torchaudio.functional.rnnt_loss(logits,padded.int(),lens,u,blank=0,reduction='none')
@torch.no_grad()
def validate(m,tok,valid):
    results=[]
    for start in (0,36):
        edits=words=0;loss=[]
        for j in range(start,start+36,12):
            b=valid[j:j+12]
            for k in range(0,len(b),3):
                micro=b[k:k+3]
                loss.extend((nll(m,*prepare(micro),[r[1] for r in micro]).cpu()/torch.tensor([len(r[1]) for r in micro])).tolist())
            enc,ll=prepare(b)
            hyp=m._greedy_frames(enc,ll,m.init_decoder_state(len(b),'cuda'),5)['hyps']
            for (_,_,_,s),seq in zip(b,hyp):
                edits+=edit_distance(s.split(),tok.decode(seq).split())
                words+=len(s.split())
        results.append(dict(errors=edits,words=words,nll=np.mean(loss)))
    return results

def train():
    torch.set_num_threads(1)
    torch.manual_seed(7301)
    assert torch.cuda.mem_get_info()[0]>1600*1024**2 and shutil.disk_usage(root).free>350*1024**2
    m,tok=load('cuda');m.requires_grad_(False)
    heads=torch.nn.ModuleList([m.decoder,m.joiner]).requires_grad_(True)
    initial=deepcopy(heads.state_dict())
    dataset=torch.load(dest/'train.pt',weights_only=True)
    valid=torch.load(dest/'valid.pt',weights_only=True)
    assert len(dataset)==768 and len(valid)==72
    base=validate(m,tok,valid)
    print('baseline',base,'parameters',sum(p.numel() for p in heads.parameters()),flush=True)
    for arm in ['control','rank']:
        if (dest/(arm+'.json')).exists():continue
        heads.load_state_dict(initial)
        opt=torch.optim.AdamW(heads.parameters(),lr=1e-4,weight_decay=0.)
        history=[];losses=[];start=time.monotonic()
        for step in range(1,65):
            lr=1e-4*min(step/4,1)*(.25+.75*(1+math.cos(math.pi*max(step-4,0)/60))/2)
            opt.param_groups[0]['lr']=lr
            b=dataset[(step-1)*12:step*12]
            denom=sum(len(r[1]) for r in b)
            opt.zero_grad()
            total=0.
            for j in range(0,12,3):
                micro=b[j:j+3];enc,ll=prepare(micro)
                pos=nll(m,enc,ll,[r[1] for r in micro])
                target=pos.sum()/denom
                total+=float(target)
                indices=[k for k,(_,a,y,_) in enumerate(micro) if a!=y and y and 1 not in y and len(y)<=160]
                if arm=='rank' and indices:
                    neg=nll(m,enc[indices,:int(ll[indices].max())],ll[indices],[micro[k][2] for k in indices])
                    target=target+.3*F.softplus(1+pos[indices]-neg).sum()/denom
                target.backward()
            norm=torch.nn.utils.clip_grad_norm_(heads.parameters(),1,error_if_nonfinite=True)
            assert norm>0
            opt.step()
            losses.append(total)
            if step in (1,5):
                print(arm,step,'peak',torch.cuda.max_memory_allocated(),'projected seconds',round((time.monotonic()-start)*64/step),flush=True)
            if step%16:continue
            scores=validate(m,tok,valid)
            rec=dict(step=step,val=scores,train_nll=np.mean(losses))
            history.append(rec);losses=[]
            print(arm,rec,flush=True)
            with (dest/f'{arm}_{step}.pt').open('xb') as f:torch.save(heads.state_dict(),f)
            if any(s['nll']>b['nll']*1.15 for s,b in zip(scores,base)):break
        eligible=[h for h in history if h['val'][0]['errors']<=base[0]['errors']+2]
        selected=min(eligible or history,key=lambda h:(sum(s['errors'] for s in h['val']),sum(s['nll'] for s in h['val'])))
        result=dict(base=base,history=history,selected=selected['step'],eligible=bool(eligible),seconds=time.monotonic()-start)
        (dest/(arm+'.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':train()

