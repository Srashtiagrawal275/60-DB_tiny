"""V6 training on pinned original corpus. Every persistent output uses exclusive creation."""
from full_plan import *
import argparse
def update(m,opt,x,l,ys):
    opt.zero_grad(set_to_none=True)
    enc,T=m.encode(x,l)
    # One encoder pass, separate loss graphs to bound dense transducer workspace.
    z=enc.detach().requires_grad_()
    n=sum(map(len,ys))
    valid=[len(y)+sum(a==b for a,b in zip(y,y[1:]))<=f for y,f in zip(ys,T.tolist())]
    ct_n=sum(len(y) for y,v in zip(ys,valid) if v)
    rn=ct=0.
    stride=max(1,min(3,24000//(int(T.max())*(max(map(len,ys))+1))))
    for j in range(0,len(ys),stride):
        a=ys[j:j+stride];length=T[j:j+stride];e=z[j:j+stride,:int(length.max())]
        y=nn.utils.rnn.pad_sequence([torch.tensor(y) for y in a],batch_first=True).cuda()
        u=torch.tensor(list(map(len,a)),device='cuda')
        dec=m.decoder(F.pad(y,(1,0)))
        logits=m.joint_logits(e,dec)
        r=torchaudio.functional.rnnt_loss(logits,y.int(),length.int(),u.int(),blank=0,reduction='sum')/n
        ok=torch.tensor(valid[j:j+stride],device='cuda')
        c=F.ctc_loss(m.ctc_out(e[ok]).log_softmax(-1).transpose(0,1),y[ok],length[ok],u[ok],blank=0,reduction='sum')/ct_n if ok.any() else r.new_zeros(())
        (r+.3*c).backward();rn+=r.item();ct+=c.item()
        del logits
    enc.backward(z.grad)
    norm=nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
    assert math.isfinite(rn+ct)
    opt.step()
    return [rn,ct,float(norm),len(ys)-sum(valid)]
def run(name,test=False,resume=None):
    plan=OUT/'existing_plan.json'
    assert hashlib.sha256(plan.read_bytes()).hexdigest()=='aafbfb9a92192c2b4f27d4d6098c487eaffdf9d5e72edd20ff6ae70c19207f28'
    cfg=json.loads(plan.read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['source']
    assert torch.cuda.mem_get_info()[0]>3100000000
    inputs()
    seed(620)
    m,t=build(name)
    m.cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,foreach=False)
    start=0
    if resume:
        z=torch.load(resume,weights_only=True,map_location='cpu')
        assert z['name']==name and z['source']==cfg['source']
        m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);start=z['step'];del z
    info,wav,sel,*_=panel()
    dev=[(info[i],wav[i]) for i in sel]
    front=LogMel().cuda()
    total=len(cfg['blocks'])
    prefix=OUT/('bounded_check_'+name if test else f'existing_{name}_{start}')
    dest=Path('D:/STT-60db-data/checkpoints/V6_original_620')
    if not test:dest.mkdir(parents=True,exist_ok=True)
    stop=total
    if not test:
        assert (OUT/'scores.csv').exists()
        check=[json.loads(k) for k in (OUT/f'bounded_check_{name}.jsonl').read_bytes().splitlines()]
        assert len(check)==4 and all(r['peak']<3700000000 for r in check)
        # One AdamW snapshot requires ~545 MB. Reserve room for it and OS operation.
        assert shutil.disk_usage(dest).free>910000000
        if start==0 and shutil.disk_usage(dest).free<1510000000:stop=1024
    ids=cfg['preflight'] if test else range(start,stop)
    begin=time.time();seen=0;seconds=0
    with path.open('rb') as db,prefix.with_suffix('.jsonl').open('x') as log:
        for j,k in enumerate(ids):
            size,offsets=cfg['blocks'][k]
            seed(621+k)
            a=[];y=[]
            for pos in offsets:
                db.seek(pos);r=json.loads(db.readline())
                assert r['text']==r['text_orig']
                raw=samples(r);assert len(raw)==r['n']
                a.append(torch.tensor(raw.astype('float32')/32768))
                ids2=t.encode(r['text_orig'])
                assert min(ids2)>=2 and t.decode(ids2)==r['text_orig']
                y.append(ids2)
            x=front(nn.utils.rnn.pad_sequence(a,batch_first=True).cuda())
            l=feature_lengths(torch.tensor(list(map(len,a)),device='cuda'))
            m.train();m.set_batch_count(k);m.context([16,32,64,-1][j] if test else size)
            lr=.0003*min((k+1)/500,1)*(.25+.75*(1+math.cos(math.pi*max(k+1-500,0)/(total-500)))/2)
            opt.param_groups[0]['lr']=lr
            rn,ct,g,bad=update(m,opt,x,l,y)
            seen+=len(a);seconds+=sum(map(len,a))/16000
            item=dict(step=k+1,chunk=m.encoder.chunk_size[0],n=len(a),lr=lr,seen=seen,hours=seconds/3600,rnnt=rn,ctc=ct,norm=g,invalid=bad,elapsed=time.time()-begin,peak=torch.cuda.max_memory_allocated())
            if not test and ((k+1)%256==0 or k+1==stop):item['validation']=validate(m,t,front,dev)
            print(json.dumps(item),file=log,flush=True)
            if test or j==0 or (k+1)%64==0:print(item,flush=True)
            if not test and (k+1==stop or (k+1==1024 and item['validation']['empty']==len(dev)) or (k+1)%256==0 and shutil.disk_usage(dest).free<910000000):
                with (dest/f'existing_{name}_step{k+1}.pt').open('xb') as f:
                    torch.save(dict(name=name,step=k+1,model=m.state_dict(),optimizer=opt.state_dict(),source=cfg['source']),f)
                print('Saved resumable state',k+1,flush=True)
                break
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=['char','sub'])
    p.add_argument('--test',action='store_true')
    p.add_argument('--resume')
    args=p.parse_args()
    run(args.name,args.test,args.resume)
