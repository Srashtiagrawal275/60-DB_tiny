"""Offline, reference-blind decoder comparison on the fixed 300 clip panel."""
import csv, sys, time, math, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from verify_hain import load,LogMel,score,p,root,align,plain,nasal
from src.evaluation.metrics import edit_distance
from src.streaming.live_v5 import sha,CK

out=root/'reports/v5_decoder_audit'
def setup():
    global m,tok,front,audio
    torch.set_num_threads(1)
    m,tok=load()
    front=LogMel()
    audio=np.load(p/'dev_audio.npz')

def beam(enc,width=4,cap=5):
    # At each frame keep blank completions and separately expand labels.
    # Cap advances time without an extra blank as in the project's greedy loop.
    ctx=m.context_size
    start=(-1,)*(ctx-1)+(0,)
    cache={}
    paths={start:0.}
    def merge(dest,h,v):
        dest[h]=float(np.logaddexp(dest[h],v)) if h in dest else float(v)
    for frame in m.joiner.encoder_proj(enc)[0]:
        done={}
        for depth in range(cap):
            keys=list(paths)
            need=list(dict.fromkeys(k[-ctx:] for k in keys if k[-ctx:] not in cache))
            if need:
                cache.update(zip(need,m._dec_step(torch.tensor(need)).unbind()))
            dp=torch.stack([cache[k[-ctx:]] for k in keys])
            lp=m.joiner.output_linear(torch.tanh(frame+dp)).log_softmax(-1).numpy()
            lp=lp.astype(np.float64)+np.array(list(paths.values()))[:,None]
            for k,v in zip(keys,lp[:,0]):merge(done,k,v)
            lp[:,0]=-np.inf
            flat=lp.ravel()
            best=np.argpartition(-flat,width-1)[:width]
            paths={}
            for index in best:
                i,t=divmod(int(index),lp.shape[1])
                h=keys[i]+(t,)
                if depth+1==cap:merge(done,h,flat[index])
                else:paths[h]=float(flat[index])
            # Beam pruning, not an exhaustive search.
            if len(done)>=width and max(flat[best])<sorted(done.values())[-width]-5:break
        paths=dict(sorted(done.items(),key=lambda z:-z[1])[:width])
    return [tok.decode(k[ctx:]).strip() for k in paths]

def rank(enc,choices):
    # Sum alignment probabilities for each complete string, with no reference input.
    names=list(dict.fromkeys(choices))
    if any(1 in tok.encode(s) for s in names):raise ValueError('Unknown token')
    costs=[]
    for i in range(0,len(names),3):costs.extend(score(m,tok,enc,names[i:i+3]))
    lp=m.ctc_out(enc).log_softmax(-1).transpose(0,1)
    targets=[torch.tensor(tok.encode(s),dtype=torch.long) for s in names]
    ctc=torch.nn.functional.ctc_loss(lp.expand(-1,len(names),-1),torch.cat(targets),
        torch.full((len(names),),enc.size(1)),torch.tensor(list(map(len,targets))),reduction='none')
    mixed=.8*np.array(costs)+.2*ctc.numpy()
    best=int(np.argmin(costs))
    return names[best],names[int(np.argmin(mixed)) if np.isfinite(mixed).any() else best]

@torch.inference_mode()
def trial(item):
    i,r=item
    wav=torch.from_numpy(audio[r['id']].astype(np.float32)/32768)
    feats=front(wav[None])
    enc,lens=m.encode(feats,torch.tensor([feats.size(1)]))
    start=time.perf_counter()
    ids=m._greedy_frames(enc,lens,m.init_decoder_state(1,'cpu'),5)['hyps'][0]
    greedy=tok.decode(ids).strip()
    t1=time.perf_counter()
    options=beam(enc)
    t2=time.perf_counter()
    exact,mixed=rank(enc,[greedy]+options)
    t3=time.perf_counter()
    ctc=tok.decode([k for k in m.ctc_out(enc)[0].argmax(-1).unique_consecutive().tolist() if k]).strip()
    # One-word contrast alternatives, proposed only from the greedy prediction.
    words=greedy.split()
    variants=[greedy]+[' '.join(words[:j]+[nasal if w==plain else plain]+words[j+1:]) for j,w in enumerate(words) if w in (plain,nasal)]
    single,fused=rank(enc,variants) if len(variants)>1 else (greedy,greedy)
    ref=r['reference'].strip()
    results=[]
    for method,hyp in [('greedy',greedy),('beam4',options[0]),('rescore',exact),('ctc20',mixed),('ctc',ctc),('pair',single),('pair_ctc20',fused)]:
        ops=align(ref.split(),hyp.split())
        results.append(dict(index=i,lang=r['lang'],method=method,words=len(ref.split()),chars=len(ref),
            edits=sum(o!='M' for o,*_ in ops),char_edits=edit_distance(ref,hyp),
            hain=ref.split().count(nasal),correct_hain=sum(a==b==nasal for _,a,b,k in ops),
            false_hain=sum(b==nasal and a!=b for _,a,b,k in ops),
            hai=ref.split().count(plain),correct_hai=sum(a==b==plain for _,a,b,k in ops),
            changed=int(hyp!=greedy),baseline_match=int(greedy==r['offline'].strip()),
            greedy_ms=round((t1-start)*1000,2),beam_ms=round((t2-t1)*1000,2),rank_ms=round((t3-t2)*1000,2)))
    return results

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    rows=list(csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig')))
    assert len(rows)==300
    with ProcessPoolExecutor(max_workers=3,initializer=setup) as pool,(out/'panel.csv').open('w',newline='') as f:
        for i,block in enumerate(pool.map(trial,enumerate(rows))):
            if i==0:
                w=csv.DictWriter(f,fieldnames=block[0].keys())
                w.writeheader()
            w.writerows(block)
            if i%10==9:
                f.flush()
                print(i+1,flush=True)
