from token_test import *
import torch,time,random,shutil
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
def data():
    from e05_train import records
    assert torch.cuda.mem_get_info()[0]>1800*1024**2 and shutil.disk_usage(D).free>300*1024**2
    sets=[]
    for k,name in [('train','diverse'),('held','reserved')]:
        x=torch.load(D/(k+'.pt'),map_location='cpu',weights_only=True)
        a=records(name)
        assert len(a)==len(x)
        sets.append([(v,r) for v,r in zip(x,a)])
    return sets
def batch(a,t):
    x,y=zip(*a)
    z=[torch.tensor(t.encode(r['text']),dtype=torch.long) for r in y]
    assert all(v.min()>=2 for v in z)
    def pad(x):return nn.utils.rnn.pad_sequence(x,batch_first=True).cuda(),torch.tensor(list(map(len,x)),device='cuda')
    return (*pad(x),*pad(z))
def save(name,pairs):
    with (D/(name+'.jsonl')).open('x',encoding='utf8') as f:
        for r,h in pairs:print(json.dumps({**{k:r[k] for k in ('id','language','text','group','n')},'hyp':h},ensure_ascii=False),file=f)
def probe():
    tr,dev=data()
    ts=toks()
    def fits(v,r):
        for t in ts:
            z=t.encode(r['text'])
            if len(z)+sum(i==j for i,j in zip(z,z[1:]))>len(v):return False
        return True
    bad=[r['id'] for v,r in tr if not fits(v,r)]
    assert len(bad)==2
    assert json.loads((D/'ctc_exclusions.json').read_text())==bad
    tr=[(v,r) for v,r in tr if r['id'] not in bad]
    for t in ts:
        if (D/f'long{len(t)}.jsonl').exists():continue
        torch.manual_seed(110)
        net=nn.Linear(224,len(t)).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        rng=random.Random(110)
        a=sorted(tr,key=lambda r:len(r[0]))
        groups=[a[i:i+32] for i in range(0,len(a),32)]
        batches=[batch(g,t) for g in groups]
        start=time.time()
        for epoch in range(24):
            rng.shuffle(batches);losses=[]
            for x,l,y,u in batches:
                opt.zero_grad()
                loss=F.ctc_loss(net(x).log_softmax(-1).transpose(0,1),y,l,u,zero_infinity=False)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
                opt.step();losses.append(loss.item())
            if epoch==7:
                original=torch.load(D/f'ctc{len(t)}.pt',weights_only=True)
                print('epoch8 max parameter difference',max((q-original[k]).abs().max().item() for k,q in net.state_dict().items()),flush=True)
                assert all(torch.isfinite(q).all() for q in net.parameters())
            print(len(t),epoch+1,sum(losses)/len(losses),round(time.time()-start,2),torch.cuda.max_memory_allocated(),flush=True)
        name=f'long{len(t)}'
        with (D/(name+'.pt')).open('xb') as f:torch.save(net.state_dict(),f)
        with torch.no_grad():
            net.cpu()
            save(name,[(r,t.decode([i for i in net(v).argmax(-1).unique_consecutive().tolist() if i])) for v,r in dev])
if __name__=='__main__':probe()

