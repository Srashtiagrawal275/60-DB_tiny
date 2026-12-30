from token_test import *
from e05_reserved import check
from e05_train import records,load,LogMel,samples,np,torch
import time,shutil
torch.set_num_threads(1)
assert shutil.disk_usage(D).free>900000000 and torch.cuda.mem_get_info()[0]>2000000000
m,t=load('cuda')
front=LogMel().cuda()
held,wav=check()
train=records('diverse')
assert not {r['group'] for r in held}&{r['group'] for r in train}
assert all(r['text']==r['text_orig'] for r in train)
@torch.no_grad()
def cache(name,rows):
    start=time.time()
    by=collections.defaultdict(list)
    for i,r in enumerate(rows):by[1+(r['n']-400)//160].append(i)
    feats=[None]*len(rows)
    for j,(n,ids) in enumerate(sorted(by.items())):
        for off in range(0,len(ids),16):
            batch=ids[off:off+16];audio=[]
            for i in batch:
                if name=='held':x=wav[i]
                else:
                    y=samples(rows[i])
                    assert hashlib.blake2b(y,digest_size=16).hexdigest()==rows[i]['digest']
                    x=y.astype('float32')/32768
                audio.append(torch.from_numpy(x))
            a=front(torch.nn.utils.rnn.pad_sequence(audio,batch_first=True).cuda())
            assert a.shape[1]==n
            enc,ll=m.encode(a,torch.full((len(ids[off:off+16]),),n,device='cuda'))
            assert (ll==enc.shape[1]).all()
            for i,e in zip(batch,enc.cpu()):feats[i]=e.clone()
        if j%100==0:print(name,j,len(by),time.time()-start,flush=True)
    with (D/(name+'.pt')).open('xb') as f:torch.save(feats,f)
    print(name,len(rows),time.time()-start,torch.cuda.max_memory_allocated(),flush=True)
cache('held',held)
cache('train',train)
