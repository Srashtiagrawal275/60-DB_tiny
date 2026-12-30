"""Paired real-background replay with DEMAND channel 1 held out from training."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import csv, json, hashlib
import numpy as np
import soundfile as sf
import benchmark_noise as bench
import compare_tail as c

root=c.base.parent
out=root/'reports/v5_noise'
sources=['STRAFFIC','PCAFETER']

def setup():
    global noise
    bench.setup()
    noise={}
    for key in sources:
        y,sr=sf.read(root/f'data/demand_eval/{key}.wav',dtype='float32')
        assert sr==16000 and y.ndim==1 and len(y)>60*sr
        noise[key]=y

def decode(y):
    return c.run(bench.model,bench.front(c.torch.from_numpy(y)[None])[0].numpy())

def trial(item):
    i,r=item
    x=bench.audio[r['id']].astype(np.float32)/32768
    ref=r['reference'].strip()
    def result(h):
        return (c.edit_distance(ref.split(),h.split()),c.edit_distance(ref,h))
    records=[(i,r['lang'],'original','-',0,len(ref.split()),len(ref),*result(r['offline'].strip()))]
    for j,key in enumerate(sources):
        y=noise[key]
        offset=int(np.random.default_rng(11400+i*2+j).integers(len(y)-len(x)+1))
        z=y[offset:offset+len(x)].astype(np.float64)
        z-=z.mean()
        rms=np.sqrt(np.mean(z*z))
        assert rms>0
        z*=np.sqrt(np.mean(x*x))/rms
        for snr in [20,10,5]:
            v=x+z*10**(-snr/20)
            v=(v/max(1,np.max(abs(v)))).astype('float32')
            records.append((i,r['lang'],key,snr,offset,len(ref.split()),len(ref),*result(decode(v))))
    return records

def background(key):
    y=noise[key]
    chunks=[y[i:i+160000] for i in range(0,len(y)-159999,160000)]
    counts=[len(decode(z).split()) for z in chunks]
    return dict(environment=key,seconds=10*len(chunks),words=sum(counts),windows_with_words=sum(v>0 for v in counts))

def summarize():
    rows=list(csv.DictReader((out/'demand.csv').open()))
    assert len(rows)==2100 and len({(r['index'],r['environment'],r['snr']) for r in rows})==len(rows)
    groups=defaultdict(list)
    for r in rows:
        for lang in ('all',r['lang']):groups[lang,r['environment'],r['snr']].append(r)
    with (out/'demand_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['lang','environment','snr','clips','WER','CER'])
        for k,g in sorted(groups.items()):
            total=lambda field:sum(int(r[field]) for r in g)
            w.writerow([*k,len(g),round(100*total('word_errors')/total('words'),2),round(100*total('char_errors')/total('chars'),2)])

if __name__=='__main__':
    rows=list(csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig')))
    assert len(rows)==300
    with ProcessPoolExecutor(max_workers=3,initializer=setup) as pool,(out/'demand.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['index','lang','environment','snr','offset','words','chars','word_errors','char_errors'])
        for i,res in enumerate(pool.map(trial,enumerate(rows))):
            w.writerows(res)
            if i%10==9:
                f.flush()
                print(i+1,flush=True)
        (out/'demand_background.json').write_text(json.dumps(list(pool.map(background,sources)),indent=2))
    summarize()
