"""E03-C. One matched change to E01 enc50: clean-view CTC consistency."""
from e01_train import *
from copy import deepcopy
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import torchaudio
dest=root/'reports/E03'
def save(name,x):
    f=dest/name
    val=json.dumps(x,sort_keys=True)
    if f.exists():assert f.read_text()==val
    else:f.write_text(val)

def main():
    torch.set_num_threads(1)
    torch.manual_seed(36200)
    assert torch.cuda.mem_get_info()[0]>1800*1024**2 and shutil.disk_usage(root).free>300*1024**2
    m,tok=load('cuda')
    m.requires_grad_(False)
    teacher=deepcopy(m)
    head=m.encoder.encoders[-1].requires_grad_(True)
    front=LogMel().cuda()
    pilot=root/'reports/original_pilot.jsonl'
    assert hashlib.sha256(pilot.read_bytes()).hexdigest()=='627059f1e8e0b9fee94e8312d1ff0f760fc845d0b161e78e42f0948a4054d6a9'
    pool=list(map(json.loads,pilot.open(encoding='utf8')))
    np.random.default_rng(36200).shuffle(pool)
    plan=json.loads((out/'enc50_manifest.json').read_text())[:384]
    assert [r[0] for r in plan]==[r['id'] for r in pool[:384]]
    save('matched_manifest.json',plan)
    rows,wav,sel,test,other=panel()
    assert not {r['group'] for r in rows}&{r['group'] for r in pool}
    pcm={};xs=[];labels=[]
    for r in pool:
        key=r['pcm_set']
        if key not in pcm:pcm[key]=np.memmap(Path('D:/STT-60db-data/packed')/(key+'.pcm'),mode='r',dtype='<i2')
        x=pcm[key][r['offset']:r['offset']+r['n']]
        assert hashlib.sha256(x).hexdigest()==r['pcm_sha256'] and r['text']==r['text_orig']
        xs.append(x.astype('float32')/32768)
        labels.append(torch.tensor(encode(tok,r['text'])))
    assert min(int(y.min()) for y in labels)>=2
    def batch(waves,y):
        f=front(pad_sequence([torch.from_numpy(w) for w in waves],batch_first=True).cuda())
        fl=feature_lengths(torch.tensor(list(map(len,waves)))).cuda()
        return f,fl,torch.cat(y).cuda(),torch.tensor(list(map(len,y)),device='cuda')
    val=[]
    for noisy in [False,True]:
        for j in range(0,len(sel),4):
            ids=sel[j:j+4]
            waves=[mix(wav[i],np.concatenate(other[j*3:j*3+3]),12,i) if noisy else wav[i] for i in ids]
            val.append(batch(waves,[torch.tensor(encode(tok,rows[i]['reference'])) for i in ids]))
    @torch.no_grad()
    def validate():
        a=[float(losses(m,*b)[1]) for b in val]
        return [float(np.mean(a[:9])),float(np.mean(a[9:]))]
    base=validate()
    assert np.allclose(base,json.loads((out/'baseline_loss.json').read_text()))
    noises={k:env(k) for k in ('PRESTO','TCAR','OMEETING','DWASHING')}
    opt=torch.optim.AdamW(head.parameters(),lr=.0002,weight_decay=0)
    history=[];metrics=[];start=time.monotonic()
    for step in range(1,49):
        i=8*(step-1);waves=[]
        for j in range(i,i+8):
            x=xs[j]
            _,kind,snr=plan[j]
            if kind!='original':
                z=noises[kind] if kind!='speech' else sum(np.resize(xs[(j+n)%len(xs)],len(x)) for n in [27,133])
                x=mix(x,z,snr,j)
            waves.append(x)
        opt.zero_grad()
        y=labels[i:i+8]
        with torch.no_grad():
            f0,fl0,_,_=batch(xs[i:i+8],y)
            clean,t0=teacher.encode(f0,fl0)
            q=teacher.ctc_out(clean).log_softmax(-1)
        f,fl,_,u=batch(waves,y)
        enc,t=m.encode(f,fl)
        assert torch.equal(t0,t)
        valid=torch.arange(enc.size(1),device='cuda')[None,:]<t[:,None]
        lp=m.ctc_out(enc).log_softmax(-1)
        kl=F.kl_div(lp[valid],q[valid],log_target=True,reduction='batchmean')
        padded=pad_sequence(y,batch_first=True).cuda()
        logits=m.joint_logits(enc,m.decoder(F.pad(padded,(1,0),value=0)))
        rnnt=torchaudio.functional.rnnt_loss(logits,padded.int(),t.int(),u.int(),blank=0,reduction='sum')/u.sum()
        loss=rnnt+0.3*kl
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
        assert norm>0
        opt.step()
        metrics.append([float(rnnt),float(kl)])
        if step in (1,5):
            print(step,'peak',torch.cuda.max_memory_allocated(),'projected s',round((time.monotonic()-start)*48/step),flush=True)
        if step%16:continue
        scores=validate()
        history.append(dict(step=step,train=np.mean(metrics,axis=0).tolist(),val=scores))
        metrics=[]
        print(history[-1],flush=True)
        with (dest/f'anchor_{step}.pt').open('xb') as f:torch.save(head.state_dict(),f)
        save(f'anchor_{step}.json',history[-1])
        if max(np.array(scores)/base)>1.1:break
if __name__=='__main__':main()
