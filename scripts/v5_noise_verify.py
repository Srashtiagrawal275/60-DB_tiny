"""Recheck stored 16-bit data and all batches using the V5 training collator."""
from v5_noise_mix import *
import sys
sys.path.insert(0,str(Path.cwd()))
from src.training.v5_r1 import batch,TOKEN,Tokenizer
from src.data.packed import PackedAudio
import torch
torch.set_num_threads(1)
tok=Tokenizer.load(TOKEN)
ds=PackedAudio(out,'pilot')
orig=PackedAudio(base,'pilot')
assert len(ds)==len(orig)==7200
clean=np.memmap(base/'pilot.pcm',mode='r',dtype='<i2')
mixed=np.memmap(out/'pilot.pcm',mode='r',dtype='<i2')
assert len(clean)==len(mixed)
noise=np.memmap(p/'library.pcm',mode='r',dtype='<i2')
sources={r['path']:r for r in json.loads((p/'screen.json').read_text()) if not r['speech']}
mix={d['index']:d for d in json.loads((out/'mixes.json').read_text())}
assert len(mix)==720
counts=defaultdict(Counter);seen=set();end=defaultdict(int);errors=[];peaks=[];stages=Counter()
for d in sorted(mix.values(),key=lambda d:(d['source'],d['noise_start'])):
    s=d['source'];a=d['noise_start']
    assert s.startswith('noise/free-sound/') and a>=end[s]
    end[s]=a+d['n']
    assert end[s]<=sources[s]['n']
for i,(d,r) in enumerate(zip(ds.items,orig.items,strict=True)):
    assert {**d,'digest':r['digest']}==r
    assert d['digest'] not in seen
    seen.add(d['digest'])
    a=d['offset'];n=d['n']
    x=clean[a:a+n];y=mixed[a:a+n]
    assert hashlib.blake2b(y,digest_size=16).hexdigest()==d['digest']
    if i not in mix:
        assert np.array_equal(x,y)
        continue
    m=mix[i];s=m['source']
    assert m['n']==n and m['lang']==d['language'] and not np.array_equal(x,y)
    start=sources[s]['offset']+m['noise_start']
    z=noise[start:start+n].astype(float)
    z-=z.mean()
    z*=rms(x.astype(float))/rms(z)*10**(-m['snr']/20)
    assert np.array_equal(y,np.rint((x+z)*m['gain']))
    signal=x*m['gain']
    measured=20*np.log10(rms(signal)/rms(y-signal))
    errors.append(abs(measured-m['snr']))
    peaks.append(max(abs(y.astype(float))))
    counts[d['language']][m['snr']]+=1
    stages[f"{i//2400+1}_{d['language']}"]+=1
assert len(stages)==9 and set(stages.values())=={80} and max(errors)<.1 and max(peaks)<=32000
assert all(dict(c)=={15:80,20:80,25:80} for c in counts.values())
for i in range(0,7200,4):
    x,l,y,u,_=batch(ds,list(range(i,i+4)),tok)
    assert x.numel()<=72*16000 and int(y.min())>=2 and torch.isfinite(x).all()
res=dict(clean=6480,mixed=len(mix),snr_by_lang=counts,mixed_per_stage=stages,mixed_hours=sum(d['n'] for d in mix.values())/57600000,
  max_snr_error_db=max(errors),peak_pcm=max(peaks),unique_backgrounds=len(end),max_uses=max(Counter(d['source'] for d in mix.values()).values()),
  screened_sources=len(sources),microbatches=1800,clean_hash=sha(base/'pilot.pcm'),hashes={k:sha(out/k) for k in ['pilot.pcm','pilot.jsonl','mixes.json','musan/screen.json']})
print(res)
(report/'noise_v1.json').write_text(json.dumps(res,indent=2))
