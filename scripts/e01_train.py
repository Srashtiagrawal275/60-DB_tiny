"""E01 matched last-stack adaptation. All paths relative to checkout."""
from replay_hain import root, torch, np, json, load, LogMel, encode, p, csv
from src.training.v5_r1 import losses
from src.data.packed import feature_lengths
from pathlib import Path
import hashlib,shutil,time,soundfile as sf
out=root/'reports/E01'
langs=['en','hi','hi-en']
def freeze(name,obj):
    f=out/name
    b=json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()
    if f.exists():assert f.read_bytes()==b,name
    else:f.write_bytes(b)

def panel():
    meta={r['id']:r for r in map(json.loads,(root/'experiments/v5/v5_dev_vaani.jsonl').open(encoding='utf8'))}
    rows=list(csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig')))
    assert all(meta[r['id']]['text']==r['reference'] and meta[r['id']]['group']==r['group'] for r in rows)
    sel=[];test=[];seen=set()
    rng=np.random.default_rng(101)
    for lang in langs:
        order=[i for i,r in enumerate(rows) if r['lang']==lang]
        rng.shuffle(order)
        local=[]
        for i in order:
            r=rows[i]
            if r['group'] not in seen and len(local)<12 and 2<float(r['seconds'])<8:
                local.append(i);seen.add(r['group'])
        assert len(local)==12
        sel.extend(local)
    for lang in langs:
        ids=[i for i,r in enumerate(rows) if r['lang']==lang and r['group'] not in seen]
        ids.sort(key=lambda i:len(rows[i]['reference'].split())/float(rows[i]['seconds']))
        assert len(ids)>=60
        test.extend([int(rng.choice(g)) for g in np.array_split(ids,60)])
    freeze('panel.json',dict(selection=sel,test=test,ids=[r['id'] for r in rows]))
    bank=np.load(p/'dev_audio.npz')
    wav=[bank[r['id']].astype('float32')/32768 for r in rows]
    groups={r['group'] for r in rows}
    other=[bank[k].astype('float32')/32768 for k,r in meta.items() if r['group'] not in groups]
    return rows,wav,sel,test,other

def env(name):
    path=(root/'data/demand_eval' if name in ['STRAFFIC','PCAFETER'] else out)/(name+'.wav')
    x,sr=sf.read(path,dtype='float32')
    assert sr==16000 and x.ndim==1 and np.isfinite(x).all() and np.std(x)>1e-5
    return x

def mix(x,z,snr,index):
    if len(z)<len(x):z=np.resize(z,len(x))
    start=(index*7919)%(len(z)-len(x)+1)
    noise=z[start:start+len(x)].astype(float)
    noise-=noise.mean()
    assert np.std(noise)>1e-7
    y=x+noise*np.sqrt(np.mean(x*x)*10**(-snr/10)/np.mean(noise*noise))
    return (y/max(1,np.max(abs(y)))).astype('float32')

def train():
    torch.set_num_threads(1)
    torch.manual_seed(36200)
    assert torch.cuda.mem_get_info()[0]>1500*1024**2 and shutil.disk_usage(root).free>300*1024**2
    m,tok=load('cuda')
    m.requires_grad_(False)
    head=m.encoder.encoders[-1].requires_grad_(True)
    initial={k:v.clone() for k,v in head.state_dict().items()}
    front=LogMel().cuda()
    pilot=root/'reports/original_pilot.jsonl'
    assert hashlib.sha256(pilot.read_bytes()).hexdigest()=='627059f1e8e0b9fee94e8312d1ff0f760fc845d0b161e78e42f0948a4054d6a9'
    pool=list(map(json.loads,pilot.open(encoding='utf8')))
    np.random.default_rng(36200).shuffle(pool)
    rows,wav,sel,test,other=panel()
    assert not {r['group'] for r in rows}&{r['group'] for r in pool}
    pcm={};xs=[];labels=[]
    for r in pool:
        key=r['pcm_set']
        if key not in pcm:pcm[key]=np.memmap(Path('D:/STT-60db-data/packed')/(key+'.pcm'),mode='r',dtype='<i2')
        x=pcm[key][r['offset']:r['offset']+r['n']]
        assert hashlib.sha256(x).hexdigest()==r['pcm_sha256']
        xs.append(x.astype('float32')/32768)
        assert r['text']==r['text_orig']
        labels.append(torch.tensor(encode(tok,r['text'])))
    assert min(int(z.min()) for z in labels)>=2
    def batch(waves,y):
        f=front(torch.nn.utils.rnn.pad_sequence([torch.from_numpy(w) for w in waves],batch_first=True).cuda())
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
    print('initial validation',base,flush=True)
    freeze('baseline_loss.json',base)
    start=time.monotonic()
    for frac in [0,25,50]:
        prefix=f'enc{frac}'
        if (out/(prefix+'.json')).exists():continue
        noises={k:env(k) for k in ('PRESTO','TCAR','OMEETING','DWASHING')} if frac else {}
        head.load_state_dict(initial)
        opt=torch.optim.AdamW(head.parameters(),lr=.0002,weight_decay=0)
        best=sum(base)/2; stale=0;history=[];plan=[];trainloss=[]
        t=time.monotonic()
        for step in range(1,97):
            i=8*(step-1);waves=[]
            for j in range(i,i+8):
                x=xs[j];kind='original';snr=None
                if (j%4 in ([1] if frac==25 else [1,3] if frac else [])):
                    k=j//2
                    kind=['PRESTO','TCAR','OMEETING','DWASHING','speech'][k%5]
                    snr=[10,13,16,19,12,15,18][k%7]
                    z=noises[kind] if kind!='speech' else sum(np.resize(xs[(j+n)%len(xs)],len(x)) for n in [27,133])
                    x=mix(x,z,snr,j)
                waves.append(x)
                plan.append([pool[j]['id'],kind,snr])
            opt.zero_grad()
            loss=losses(m,*batch(waves,labels[i:i+8]))[1]
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
            assert norm>0
            opt.step()
            trainloss.append(float(loss))
            if step in (1,10):
                print(prefix,step,'peak',torch.cuda.max_memory_allocated(),'projected seconds excluding validation',round((time.monotonic()-t)*96/step),flush=True)
            if step%16:continue
            scores=validate()
            path=out/f'{prefix}_{step}.pt'
            with path.open('xb') as f:torch.save(head.state_dict(),f)
            history.append(dict(step=step,train=np.mean(trainloss),val=scores))
            trainloss=[]
            print(prefix,history[-1],flush=True)
            if np.mean(scores)<best:
                best=np.mean(scores);stale=0
            else:stale+=1
            if stale>=2:break
        selected=min(history,key=lambda h:sum(h['val']))['step']
        freeze(prefix+'_manifest.json',plan)
        freeze(prefix+'.json',dict(history=history,selected=selected,elapsed=time.monotonic()-t))
    print('seconds',time.monotonic()-start)
if __name__=='__main__':train()
