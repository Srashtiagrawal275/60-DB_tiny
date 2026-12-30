from v6 import *
from e05_train import records,samples,LogMel,load,inspect
from src.streaming.v5_r1 import V5Stream
from src.training.v5_r1 import losses
import time,random,shutil,hashlib
def run():
    assert torch.cuda.mem_get_info()[0]>2500000000 and shutil.disk_usage(D).free>700000000
    torch.manual_seed(620);random.seed(620)
    m=V6();tok=tokenizer()
    assert m.num_params()==44999782 and len(tok)==1024
    v,_=load()
    m.cmvn_mean.copy_(v.cmvn_mean);m.cmvn_std.copy_(v.cmvn_std)
    del v
    tr=records('diverse')
    m=m.cuda().train()
    front=LogMel().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=2e-5,foreach=False)
    logs=[]
    for j,(lang,chunk) in enumerate(zip(['en','hi','hi-en','en'],[16,32,64,-1])):
        r=min((r for r in tr if r['language']==lang),key=lambda row:abs(row['n']-16000*(2.5+j)))
        assert r['text']==r['text_orig'] and inspect(r)['digest']==r['digest']
        x=torch.tensor(samples(r).astype('float32')/32768)
        feat=front(x[None].cuda());fl=torch.tensor([feat.size(1)],device='cuda')
        y=torch.tensor(tok.encode(r['text']),device='cuda')
        assert y.min()>=2 and tok.decode(y.tolist())==r['text']
        m.context(chunk);m.set_batch_count(j)
        start=time.time();opt.zero_grad(set_to_none=True)
        loss,rn,ct,valid=losses(m,feat,fl,y,torch.tensor([len(y)],device='cuda'))
        assert valid.all()
        loss.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        for sub in (m.encoder_embed,m.encoder,m.decoder.local,m.decoder.memory,m.decoder.gate,m.joiner,m.ctc_out):
            assert any(p.grad is not None and p.grad.abs().max()>0 for p in sub.parameters())
        opt.step();torch.cuda.synchronize()
        logs.append(dict(id=r['id'],language=lang,chunk=chunk,seconds=time.time()-start,audio=len(x)/16000,rnnt=float(rn),ctc=float(ct),norm=float(norm),peak=torch.cuda.max_memory_allocated()))
        print(logs[-1],flush=True)
    with torch.no_grad():
        m.cpu().eval();front.cpu()
        seq=torch.tensor([[0]+tok.encode('a test'),[0]+tok.encode('a test')])
        seq[1,1]=2
        targets=m.joiner.decoder_proj(m.decoder(seq))
        ctx=torch.full((2,2),-1);h=None
        for i,col in enumerate(seq.T):
            ctx=torch.stack([ctx[:,-1],col],1)
            pred,h=m.predict(ctx,h)
            assert torch.allclose(pred,targets[:,i],atol=1e-4,rtol=1e-4)
        counts=[]
        for n in (7440,12913,len(x)):
            f=front(x[None,:n])
            enc,ll=m.encode(f,torch.tensor([f.size(1)]))
            ids=m.greedy_rnnt(f,torch.tensor([f.size(1)]))[0]
            s=V5Stream(m);parts=[]
            emit=s._emit
            def collect(e):
                parts.append(e);emit(e)
            s._emit=collect
            for a in x[:n].split(320):s.push(a)
            s.push(x[:0],True)
            gap=float((torch.cat(parts,1)-enc).abs().max())
            print('parity',n,len(ids),gap,s.dec['hyps'][0]==ids,flush=True)
            assert gap<.001 and s.dec['hyps'][0]==ids
            counts.append(dict(samples=n,frames=int(ll),gap=gap))
    (D/'smoke.json').write_text(json.dumps(dict(params=m.param_breakdown(),steps=logs,parity=counts),indent=2))
if __name__=='__main__':run()

