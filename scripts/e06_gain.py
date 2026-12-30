from e06_diag import *
from src.training.v5_r1 import losses
@torch.inference_mode()
def measure():
 torch.set_num_threads(1);m,t=load('cuda');front=LogMel().cuda();bank=np.load(p/'dev_audio.npz')
 with (d/'gain.jsonl').open('w') as out:
    for i,r in enumerate(json.loads((d/'panel.json').read_text())):
        pcm=bank[r['id']] if r['part']=='dev' else samples(r)
        x=torch.from_numpy(pcm.astype('float32')/32768).cuda()
        # Apply the same causal gain rule to both levels after a 400ms calibration.
        def adjust(a):
            return (a*(.05/a[:6400].square().mean().sqrt().clamp_min(.0001)).clamp(.25,16)).clamp(-1,1)
        xs=torch.stack([x,x*.1,adjust(x),adjust(x*.1)])
        f=front(xs);ll=torch.full((4,),f.size(1),device='cuda')
        ids=encode(t,r['text']);assert 1 not in ids
        _,rn,ct,valid=losses(m,f[:1],ll[:1],torch.tensor(ids,device='cuda'),torch.tensor([len(ids)],device='cuda'))
        enc,L=m.encode(f,ll)
        hyp=cpu._greedy_frames(enc.cpu(),L.cpu(),cpu.init_decoder_state(4,'cpu'),5)['hyps']
        preds=[t.decode(h).strip() for h in hyp]
        print(json.dumps(dict(pair=r['pair'],part=r['part'],lang=r['language'],rn=float(rn),ct=float(ct) if valid.item() else None,preds=preds)),file=out,flush=True)
        if i%100==0:print(i,flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);cpu,_=load();measure()
