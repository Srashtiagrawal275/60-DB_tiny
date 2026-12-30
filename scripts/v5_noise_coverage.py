"""Descriptive coverage only. Separate benchmark audio never enters the training pack."""
from pathlib import Path
import json,numpy as np, soundfile as sf
from collections import Counter
p=Path('hf_access_test/noise_v1')
library={r['path']:r for r in json.loads((p/'musan/screen.json').read_text())}
noise=np.memmap(p/'musan/library.pcm',dtype='<i2',mode='r')
rows=list(map(json.loads,(p/'pilot.jsonl').read_text(encoding='utf8').splitlines()))
mix=json.loads((p/'mixes.json').read_text())
def stats(x):
    x=x.astype(float); x-=x.mean()
    frames=x[:len(x)//1600*1600].reshape(-1,1600)
    power=np.mean(abs(np.fft.rfft(frames*np.hanning(1600)))**2,axis=0)
    levels=10*np.log10(np.mean(frames**2,axis=1)+1e-12)
    return [100*power[30:340].sum()/power.sum(),100*power[:30].sum()/power.sum(),np.percentile(levels,90)-np.percentile(levels,10)]
def summary(a):return np.percentile(a,[10,50,90],axis=0).round(2).tolist()
features=[];langs=[];speeds=[]
for m in mix:
    r=rows[m['index']];assert r['language']==m['lang']
    f=library[m['source']];assert not f['speech']
    start=f['offset']+m['noise_start']
    features.append(stats(noise[start:start+m['n']]))
    langs.append(m['lang']);speeds.append(len(r['text_norm'].split())*16000/m['n'])
features=np.array(features)
res=dict(feature_order=['300_to_3400_Hz_pct','below_300_Hz_pct','100ms_level_P90_minus_P10_db'],percentiles=[10,50,90],training=summary(features),language={},snr=Counter(d['snr'] for d in mix))
for l in ['en','hi','hi-en']:
    idx=np.array(langs)==l
    res['language'][l]=dict(fast_3_5=int(sum(np.array(speeds)[idx]>=3.5)),mixed=int(idx.sum()),first50_fast=sum(1 for i,m in enumerate(mix) if idx[i] and m['index']<2400 and speeds[i]>=3.5))
for env in ['PCAFETER','STRAFFIC']:
    x,sr=sf.read('data/demand_eval/'+env+'.wav',dtype='int16')
    assert sr==16000 and x.ndim==1
    # One length-matched window per mix. Overlapping windows describe this track only.
    rng=np.random.default_rng(550)
    a=np.array([stats(x[start:start+m['n']]) for m in mix for start in [rng.integers(len(x)-m['n']+1)]])
    lo,hi=np.percentile(a,[10,90],axis=0)
    inside=np.all((features>=lo)&(features<=hi),axis=1)
    res[env]=dict(reference=summary(a),all_three_in_range=int(inside.sum()),per_feature=np.sum((features>=lo)&(features<=hi),axis=0).tolist())
print(res)
Path('reports/phase1/noise_coverage.json').write_text(json.dumps(res,indent=2))
