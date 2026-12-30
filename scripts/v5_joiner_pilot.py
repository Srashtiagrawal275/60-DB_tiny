"""Matched joiner projection updates, original packed transcripts only."""
import time, hashlib, shutil
from replay_hain import root, torch, np, json, load, LogMel, encode
from src.training.v5_r1 import losses
from src.data.packed import feature_lengths
from pathlib import Path

out=root/'reports'
def train():
    torch.set_num_threads(1)
    torch.manual_seed(36200)
    assert torch.cuda.mem_get_info()[0]>1200*1024**2 and shutil.disk_usage(root).free>100*1024**2
    m,tok=load('cuda')
    m.requires_grad_(False)
    head=m.joiner.encoder_proj.requires_grad_(True)
    initial={k:v.clone() for k,v in head.state_dict().items()}
    front=LogMel().cuda()
    assert hashlib.sha256((out/'original_pilot.jsonl').read_bytes()).hexdigest()=='627059f1e8e0b9fee94e8312d1ff0f760fc845d0b161e78e42f0948a4054d6a9'
    pool=list(map(json.loads,(out/'original_pilot.jsonl').open(encoding='utf8')))
    rng=np.random.default_rng(36200)
    rng.shuffle(pool)
    pcm={}
    xs=[]
    labels=[]
    for r in pool:
        key=r['pcm_set']
        if key not in pcm:pcm[key]=np.memmap(Path('D:/STT-60db-data/packed')/(key+'.pcm'),mode='r',dtype='<i2')
        x=pcm[key][r['offset']:r['offset']+r['n']]
        assert hashlib.sha256(x).hexdigest()==r['pcm_sha256']
        xs.append(x.astype('float32')/32768)
        assert r['text']==r['text_orig']
        labels.append(torch.tensor(encode(tok,r['text'])))
    assert min(int(z.min()) for z in labels)>=2
    for arm in ['clean','babble']:
        head.load_state_dict(initial)
        opt=torch.optim.AdamW(head.parameters(),lr=.0002,weight_decay=0)
        start=time.monotonic()
        for i in range(0,len(xs),8):
            waves=[]
            for j in range(i,i+8):
                x=xs[j]
                if arm=='babble' and j%2:
                    z=sum(np.resize(xs[(j+k)%len(xs)],len(x)) for k in (27,133,271,411))
                    x=x+z*np.sqrt(.1*np.mean(x*x)/np.mean(z*z))
                    x=x/max(1.,np.max(abs(x)))
                waves.append(torch.from_numpy(x))
            f=front(torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).cuda())
            fl=feature_lengths(torch.tensor(list(map(len,waves)))).cuda()
            y=labels[i:i+8]
            opt.zero_grad()
            loss=losses(m,f,fl,torch.cat(y).cuda(),torch.tensor(list(map(len,y)),device='cuda'))[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True)
            opt.step()
            if i in (0,72,760):
                elapsed=time.monotonic()-start
                print(arm,i+8,elapsed,'projected seconds per arm',elapsed*768/(i+8),'peak',torch.cuda.max_memory_allocated(),flush=True)
                if i==72 and elapsed>90:raise RuntimeError('pilot time budget')
        with (out/f'J01_{arm}.pt').open('xb') as f:
            torch.save(head.state_dict(),f)
if __name__=='__main__':
    train()
