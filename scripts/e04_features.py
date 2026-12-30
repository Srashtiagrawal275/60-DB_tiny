"""Cache frozen V5 encoder and fixed competing hypotheses. No transcript edits."""
from e01_eval import *
from e04_manifest import dest,read,samples,inspect
def batchenc(m,front,waves):
    f=front(torch.nn.utils.rnn.pad_sequence([torch.from_numpy(x) for x in waves],batch_first=True).cuda())
    lens=feature_lengths(torch.tensor(list(map(len,waves)))).cuda()
    enc,ll=m.encode(f,lens)
    return enc,ll

@torch.no_grad()
def build():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    front=LogMel().cuda()
    records=list(read(dest/'train.jsonl'))
    assert len(records)==768
    noises={n:env(n) for n in ['TCAR','PRESTO','OMEETING','DWASHING']}
    xs=[]
    for r in records:
        assert inspect(r)['digest']==r['digest']
        xs.append(samples(r).astype('float32')/32768)
    train=[]
    for j,r in enumerate(records):
        x=xs[j]
        if 'noise' in r:
            z=noises[r['noise']] if r['noise']!='speech' else np.concatenate([xs[(j+d)%len(xs)] for d in (27,133,211)])
            x=mix(x,z,r['snr'],j)
        train.append((x,r['text']))
    rows,wav,sel,test,other=panel()
    valid=[(mix(wav[i],np.concatenate(other[j*3:j*3+3]),12,i) if noisy else wav[i],rows[i]['reference']) for noisy in (False,True) for j in range(0,36,4) for i in sel[j:j+4]]
    for key,items in [('train',train),('valid',valid)]:
        path=dest/(key+'.pt')
        if path.exists():continue
        data=[]
        for j in range(0,len(items),12):
            block=items[j:j+12]
            enc,ll=batchenc(m,front,[x for x,_ in block])
            hyp=m._greedy_frames(enc,ll,m.init_decoder_state(len(block),'cuda'),5)['hyps']
            for k,(_,text) in enumerate(block):
                ref=encode(tok,text)
                assert 1 not in ref
                data.append((enc[k,:int(ll[k])].cpu(),ref,hyp[k],text))
            if j%192==0:print(key,j,flush=True)
        tmp=path.with_suffix('.part')
        torch.save(data,tmp)
        tmp.rename(path)
        print(key,len(data),sum(a!=b for _,a,b,_ in data),flush=True)
if __name__=='__main__':build()
