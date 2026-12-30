from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from v6 import *
from src.text.tokenizer import Tokenizer
from src.data.packed import feature_lengths
from e05_train import samples,load,LogMel,records
from e01_train import panel
from src.evaluation.metrics import edit_distance
from torch.nn import functional as F
import torchaudio,random,math,time,hashlib,shutil,numpy as np
class Arm(V6):
    def __init__(self,n):
        Zipformer2Transducer.__init__(self,80,n,**CFG)
        self.decoder=Predictor(self.decoder)
def seed(i):
    torch.manual_seed(i);random.seed(i);np.random.seed(i)
def build(name):
    seed(620)
    m=Arm(1024)
    tok=tokenizer()
    if name=='char':
        tok=Tokenizer.load(ROOT/'tokenizers/cp_test4_v1.json')
        c=Arm(len(tok))
        original=m.state_dict()
        for k,w in c.state_dict().items():
            assert w.shape==original[k].shape or (w.size(0)==101 and original[k].size(0)==1024)
            w.copy_(original[k][:101] if w.shape!=original[k].shape else original[k])
        m=c
    v,_=load();m.set_cmvn(v.cmvn_mean,v.cmvn_std)
    return m,tok
def inputs():
    b=(D/'pilot.jsonl').read_bytes()
    assert hashlib.sha256(b).hexdigest()=='eadef12a1ec2f873ed66841211990dc5763285370233adfe1d5a795a51db0389'
    assert hashlib.sha256((ROOT/'reports/E11/sp1024.model').read_bytes()).hexdigest()=='1900a92518f417b383136a9f699d172066c244e8d269cced1f34d35fcf25146f'
    rows=list(map(json.loads,b.splitlines()))
    for r,s in zip(rows,records('diverse'),strict=True):
        assert r['id']==s['id'] and r['text_orig']==s['text']==s['text_orig']
    return rows
def batch(rows,t,front):
    xs=[];ys=[]
    for r in rows:
        a=samples(r)
        assert hashlib.blake2b(a,digest_size=16).hexdigest()==r['digest']
        xs.append(torch.tensor(a.astype('float32')/32768))
        y=t.encode(r['text_orig'])
        assert min(y)>=2 and t.decode(y)==r['text_orig']
        ys.append(y)
    x=front(nn.utils.rnn.pad_sequence(xs,batch_first=True).cuda())
    l=feature_lengths(torch.tensor(list(map(len,xs)),device='cuda'))
    return x,l,ys
def update(m,opt,x,l,ys):
    opt.zero_grad(set_to_none=True)
    enc,T=m.encode(x,l)
    # One encoder pass, separate loss graphs to bound dense transducer workspace.
    z=enc.detach().requires_grad_()
    n=sum(map(len,ys))
    valid=[len(y)+sum(a==b for a,b in zip(y,y[1:]))<=f for y,f in zip(ys,T.tolist())]
    ct_n=sum(len(y) for y,v in zip(ys,valid) if v)
    rn=ct=0.
    for j in range(0,len(ys),3):
        a=ys[j:j+3];length=T[j:j+3];e=z[j:j+3,:int(length.max())]
        y=nn.utils.rnn.pad_sequence([torch.tensor(y) for y in a],batch_first=True).cuda()
        u=torch.tensor(list(map(len,a)),device='cuda')
        dec=m.decoder(F.pad(y,(1,0)))
        logits=m.joint_logits(e,dec)
        r=torchaudio.functional.rnnt_loss(logits,y.int(),length.int(),u.int(),blank=0,reduction='sum')/n
        ok=torch.tensor(valid[j:j+3],device='cuda')
        c=F.ctc_loss(m.ctc_out(e[ok]).log_softmax(-1).transpose(0,1),y[ok],length[ok],u[ok],blank=0,reduction='sum')/ct_n if ok.any() else r.new_zeros(())
        (r+.3*c).backward();rn+=r.item();ct+=c.item()
        del logits
    enc.backward(z.grad)
    norm=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
    assert math.isfinite(rn+ct)
    opt.step()
    return [rn,ct,float(norm),len(ys)-sum(valid)]
@torch.no_grad()
def validate(m,t,front,dev):
    m.eval()
    result=[]
    for r,x in dev:
        f=front(torch.from_numpy(x)[None].cuda())
        enc,ll=m.encode(f,torch.tensor([f.shape[1]],device='cuda'))
        ids=m._greedy_frames(enc,ll,m.init_decoder_state(1,'cuda'),5)['hyps'][0]
        h=t.decode(ids).strip();s=r['reference'].strip()
        result.append([edit_distance(s.split(),h.split()),len(s.split()),edit_distance(s,h),len(s),int(not h)])
    a,b,c,d,k=np.sum(result,axis=0).tolist()
    return dict(wer=100*a/b,cer=100*c/d,empty=k,n=len(dev))
def train(name,smoke=False):
    rows=inputs()
    info,wav,sel,*_=panel()
    dev=[(info[i],wav[i]) for i in sel]
    assert not {r['group'] for r in rows}&{r['group'] for r,x in dev}
    m,t=build(name);m.cuda()
    front=LogMel().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,foreach=False)
    print(name,m.num_params(),flush=True)
    assert shutil.disk_usage(D).free>850000000 and torch.cuda.mem_get_info()[0]>2100000000
    start=time.time();log=[]
    steps=range(1,257)
    if smoke:steps=[1,2,3,4]
    for step in steps:
        seed(620+step);m.train();m.set_batch_count(step-1)
        a=rows[(step-1)*12:12*step]
        cs=a[0]['chunk'];m.context(cs)
        assert all(r['step']==step and r['chunk']==cs for r in a)
        lr=.0003*min(step/16,1)*(.25+.75*(1+math.cos(math.pi*max(step-16,0)/240))/2)
        opt.param_groups[0]['lr']=lr
        r,c,g,bad=update(m,opt,*batch(a,t,front))
        item=dict(step=step,chunk=cs,lr=lr,rnnt=r,ctc=c,norm=g,invalid=bad,elapsed=time.time()-start,peak=torch.cuda.max_memory_allocated())
        if step%64==0 or smoke and step==4:
            item['validation']=validate(m,t,front,dev if not smoke else dev[::12])
        log.append(item)
        if smoke or step%16==0:print(name,item,flush=True)
        if not smoke and step in [128,256]:
            state=dict(model=m.state_dict(),name=name,step=step)
            if step==256:state['optimizer']=opt.state_dict()
            with (OUT/f'{name}_{step}.pt').open('xb') as f:torch.save(state,f)
        with (OUT/(name+('_smoke' if smoke else '')+'.jsonl')).open('x' if step==1 else 'a') as f:print(json.dumps(item),file=f)
if __name__=='__main__':
    train(sys.argv[1],'--smoke' in sys.argv)
