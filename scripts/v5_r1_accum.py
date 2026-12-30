"""One bounded, accumulated GPU update. No persistent model output."""
import yaml,random,hashlib,torch
from src.training.v5_r1 import initialize,commit,batch,losses,K
from scripts.v5_r1_data import ROOT,TRAIN,PD,TOKEN,Tokenizer,rows
from src.audio.features import LogMel
from src.data.packed import feature_lengths,PackedAudio

def main():
    cfg=yaml.safe_load((ROOT/'configs/v5_r1_qualification.yaml').read_text(encoding='utf-8-sig'))
    assert cfg['max_successful_updates']==1 and cfg['grad_accum']==4
    assert cfg['version']=='v5-r1' and cfg['target']=='text_norm' and cfg['ctc_policy']=='feasible_only'
    assert cfg['optimizer']=='migrate_scaled_adam' and cfg['schedule']=='continue_eden'
    assert ROOT/cfg['manifest']==TRAIN and hashlib.sha256(TRAIN.read_bytes()).hexdigest()==cfg['sha256']
    torch.set_num_threads(2);random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    ds=PackedAudio(PD,'v1_val');ds.items=[]
    # Four duration buckets, each padded up to the historical 72 second limit.
    groups={n:[] for n in [3,4,6,8]}
    for d in rows(TRAIN):
        sec=d['n']/16000
        for n,ix in groups.items():
            if n-.2<=sec<=n and len(ix)<cfg['batch_seconds']//n:
                ix.append(len(ds.items));ds.items.append(d)
        if all(len(ix)==cfg['batch_seconds']//n for n,ix in groups.items()):break
    assert len(ds.items)==63
    m,opt,sched,scaler,state=initialize('cuda')
    tok=Tokenizer.load(TOKEN);f=LogMel().cuda()
    m.train();m.set_batch_count(state['update']*cfg['batch_seconds']*cfg['grad_accum']/57.6)
    torch.cuda.reset_peak_memory_stats()
    for attempt in range(6):
        seconds=0
        for ix in groups.values():
            wav,l,y,u,_=batch(ds,ix,tok);seconds+=l.sum().item()/16000
            feats=f(wav.cuda())
            with torch.autocast('cuda'):
                loss,r,c,valid=losses(m,feats,feature_lengths(l).cuda(),y.cuda(),u.cuda())
            assert torch.isfinite(loss)
            scaler.scale(loss/cfg['grad_accum']).backward()
            print(len(ix),l.sum().item()/16000,loss.item(),int(valid.sum()),flush=True)
            del feats,loss,r,c
        scaler.unscale_(opt)
        finite=all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        if commit(opt,sched,scaler,state,seconds):
            assert finite
            break
        print('Retry',scaler.get_scale())
    assert state['update']==36201 and all(torch.isfinite(p).all() for p in m.parameters())
    assert all(torch.isfinite(v).all() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
    print('OK',state,seconds,opt.param_groups[0]['lr'],scaler.get_scale(),torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':main()
