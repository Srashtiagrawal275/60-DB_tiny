"""Pilot audio integrity and a source-stratified in-sample contrast check."""
import hashlib,json,csv,random,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from replay_hain import root,load,LogMel,align,plain,nasal
from src.data.packed import PackedAudio,feature_lengths
from scripts.v5_r1_data import target

out=root/'reports/v5_decoder_audit'
out.mkdir(exist_ok=True)
pilot=list(map(json.loads,(root/'reports/model2_v5_pilot250/pilot.jsonl').open(encoding='utf8')))
def dataset():
    ids={d['id'] for d in pilot}
    ds=PackedAudio.__new__(PackedAudio)
    ds._dir=Path('D:/STT-60db-data/packed')
    ds.pcm=None
    ds._pcms={}
    with (root/'data/manifests/model2_v5_train_manual_filtered.jsonl').open(encoding='utf8') as f:
        by={r['id']:r for r in map(json.loads,f) if r['id'] in ids}
    ds.items=[by[d['id']] for d in pilot]
    assert len(ids)==len(ds)==12000
    return ds

def check(ds):
    buckets=defaultdict(list)
    totals=Counter()
    digests=defaultdict(set)
    for i,d in enumerate(ds.items):
        item=pilot[i]
        label=target(d)
        assert label==item['text_norm'] and d['text_orig']==item['text_orig']
        x=ds.wav(i)
        assert x.size==item['n']==d['n']
        raw=(x*32768).astype('<i2').tobytes()
        assert hashlib.blake2b(raw,digest_size=16).hexdigest()==item['digest']
        digests[item['digest']].add(label)
        totals['matched']+=1
        totals['silent']+=int(not x.any())
        totals['multiple_forms']+=int(sum(w in (plain,nasal) for w in label.split())>1)
        if sum(w in (plain,nasal) for w in label.split())!=1:continue
        t='hain' if nasal in label.split() else 'hai'
        buckets[d['source'],t].append(i)
    totals['unique_audio']=len(digests)
    totals['conflicting_digest_labels']=sum(len(v)>1 for v in digests.values())
    rng=random.Random(659)
    picks=[]
    for source in sorted({k[0] for k in buckets}):
        n=min(20,len(buckets[source,'hai']),len(buckets[source,'hain']))
        for t in ['hai','hain']:
            picks.extend(rng.sample(buckets[source,t],n))
    (out/'training_integrity.json').write_text(json.dumps(dict(totals=totals,selected=len(picks),available={str(k):len(v) for k,v in buckets.items()}),indent=2))
    print(totals,len(picks),flush=True)
    return sorted(picks,key=lambda i:ds.items[i]['n'])

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    ds=dataset()
    picks=check(ds)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    m,tok=load(dev)
    front=LogMel().to(dev)
    with (out/'training_probe.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pilot_index','source','target','position','rnnt','ctc'])
        for start in range(0,len(picks),12):
            group=picks[start:start+12]
            xs=[torch.from_numpy(ds.wav(i)) for i in group]
            feats=front(torch.nn.utils.rnn.pad_sequence(xs,batch_first=True).to(dev))
            enc,ll=m.encode(feats,feature_lengths(torch.tensor([len(x) for x in xs])).to(dev))
            hyps=m._greedy_frames(enc,ll,m.init_decoder_state(len(group),dev),5)['hyps']
            aux=m.ctc_out(enc).argmax(-1).cpu()
            for j,i in enumerate(group):
                ref=pilot[i]['text_norm'].split()
                a=nasal if nasal in ref else plain
                pos=ref.index(a)
                def form(text):
                    result=next(y for op,x,y,k in align(ref,text.split()) if op!='I' and k==pos)
                    return {plain:'hai',nasal:'hain','':'deleted'}.get(result,'other')
                ctc=tok.decode([v for v in aux[j,:int(ll[j])].unique_consecutive().tolist() if v])
                w.writerow([i,ds.items[i]['source'],'hain' if a==nasal else 'hai','last' if pos==len(ref)-1 else 'internal',form(tok.decode(hyps[j])),form(ctc)])
            f.flush()

if __name__=='__main__':run()
