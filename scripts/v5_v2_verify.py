"""Verify source provenance, SNR, samples, unchanged targets and loader compatibility."""
import sys,csv
from v5_v2_mix import *
sys.path.insert(0,str(Path.cwd()))
from src.training.v5_r1 import batch,TOKEN,Tokenizer
from src.data.packed import PackedAudio
import torch
torch.set_num_threads(1)
tok=Tokenizer.load(TOKEN)
ds=PackedAudio(out,'pilot');orig=PackedAudio(base,'pilot')
assert len(ds)==len(orig)==7200
raw=np.memmap(base/'pilot.pcm',mode='r',dtype='<i2')
pcm=np.memmap(out/'pilot.pcm',mode='r',dtype='<i2')
assert len(raw)==len(pcm)
sources=json.loads((out/'library.json').read_text())
lib=np.memmap(out/'library.pcm',mode='r',dtype='<i2')
mix={m['index']:m for m in json.loads((out/'mixes.json').read_text())}
assert len(mix)==720
stage=defaultdict(Counter);cats=defaultdict(Counter);seen=set();end=Counter();noises=set();errors=[];amount=Counter();labels=Counter()
ground={r['fname']:r for r in csv.DictReader((out/'fsd/dev.csv').open())}
meta=json.loads((out/'fsd/dev_clips_info_FSD50K.json').read_text(encoding='utf8'))
for m in sorted(mix.values(),key=lambda m:(m['source'],m['start'])):
    k=m['source']
    if m['category']=='synthetic':continue
    s=sources[k]
    assert s['category']==m['category'] and ground[k]['split']=='train'
    assert s['license']==meta[k]['license']=='http://creativecommons.org/publicdomain/zero/1.0/'
    assert sorted(ground[k]['labels'].split(','))==s['labels']
    assert end[k]<=m['start'] and m['start']+m['n']<=s['n']
    labels.update(s['labels']);end[k]=m['start']+m['n']
    assert hashlib.sha256(lib[s['offset']:s['offset']+s['n']]).hexdigest()==s['sha256']
for i,(a,b) in enumerate(zip(ds.items,orig.items,strict=True)):
    assert {**a,'digest':b['digest']}==b and a['digest'] not in seen
    seen.add(a['digest'])
    start=a['offset'];n=a['n']
    x=raw[start:start+n].astype(float);y=pcm[start:start+n]
    assert hashlib.blake2b(y,digest_size=16).hexdigest()==a['digest']
    if i not in mix:
        assert np.array_equal(x,y)
        continue
    m=mix[i];cat=m['category'];k=m['source']
    assert (a['language'],n,fast(a))==(m['lang'],m['n'],m['fast'])
    if cat=='synthetic':z=synthetic(n,i)
    else:
        j=sources[k]['offset']+m['start']
        z=lib[j:j+n].astype(float)
    fingerprint=hashlib.sha256(z).hexdigest()
    assert fingerprint not in noises;noises.add(fingerprint)
    z-=z.mean();z*=rms(x)/rms(z)*10**(-m['snr']/20)
    assert np.array_equal(y,np.rint((x+z)*m['gain'])) and max(abs(y.astype(float)))<=32000
    speech=x*m['gain'];v=20*np.log10(rms(speech)/rms(y-speech))
    errors.append(abs(v-m['snr']))
    key=f"{i//2400+1}_{a['language']}"
    stage[key].update([m['snr']]);stage[key]['fast']+=int(fast(a))
    cats[key][cat]+=1;amount[cat]+=n
assert len(stage)==9 and all(dict(c)=={**levels,'fast':20} for c in stage.values())
assert all(dict(c)==categories for c in cats.values()) and max(errors)<.1
for i in range(0,len(ds),4):
    x,l,y,u,_=batch(ds,list(range(i,i+4)),tok)
    assert x.numel()<=72*16000 and torch.isfinite(x).all() and y.min()>=2
res=dict(unchanged=6480,mixed=720,fast=180,per_stage_language=stage,category_counts={c:q*9 for c,q in categories.items()},
    category_seconds={k:round(v/16000,2) for k,v in amount.items()},mixed_hours=sum(amount.values())/57600000,selected_source_labels=labels,
    unique_background_files=len(end),unique_windows=len(noises),max_snr_error=max(errors),loader_batches=1800,
    hashes={name:sha(out/name) for name in ['pilot.jsonl','pilot.pcm','mixes.json','library.json','library.pcm']},clean_hash=sha(base/'pilot.pcm'))
print(res['category_seconds'],max(errors),len(end))
(report/'noise_v2.json').write_text(json.dumps(res,indent=2))
