"""Compare the same 24 seen and 36 validation clips across selected models."""
from e01_eval import *
@torch.no_grad()
def probe():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    heads=candidates(m)
    front=LogMel().cuda()
    pool=list(map(json.loads,(root/'reports/original_pilot.jsonl').open(encoding='utf8')))
    np.random.default_rng(36200).shuffle(pool)
    rows,wav,sel,test,other=panel()
    samples=[]
    for j,r in enumerate(pool[:48:2]):
        p=Path('D:/STT-60db-data/packed')/(r['pcm_set']+'.pcm')
        x=np.memmap(p,dtype='<i2',mode='r',offset=r['offset']*2,shape=r['n'])
        assert hashlib.sha256(x).hexdigest()==r['pcm_sha256']
        samples.append(('seen',x.astype('float32')/32768,r['text']))
    samples.extend(('selection',wav[i],rows[i]['reference']) for i in sel)
    totals={k:Counter() for k in heads}
    for j in range(0,len(samples),4):
        block=samples[j:j+4]
        waves=[torch.from_numpy(x) for _,x,_ in block]
        f=front(torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).cuda())
        fl=feature_lengths(torch.tensor(list(map(len,waves)))).cuda()
        labs=[torch.tensor(encode(tok,s)) for _,_,s in block]
        y=torch.cat(labs).cuda()
        u=torch.tensor(list(map(len,labs)),device='cuda')
        for name,h in heads.items():
            m.encoder.encoders[-1]=h
            loss=losses(m,f,fl,y,u)[1]
            totals[name][block[0][0]]+=float(loss)
    for name,v in totals.items():
        v['seen']/=6
        v['selection']/=9
        print(name,v)
    freeze('loss_probe.json',totals)
if __name__=='__main__':probe()
