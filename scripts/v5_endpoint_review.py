"""High endpoint energy is a review signal, not a human cut label."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,csv,json,html,wave
base=Path('reports')
work=Path('hf_access_test/finetune_v1')
def flags(x):
    e=10*np.log10(np.maximum((x[:len(x)//160*160].reshape(-1,160)**2).mean(1),1e-10))
    return bool(e[-3:].max()>np.percentile(e,90)-6)
totals=defaultdict(Counter)
with np.load(base/'model2_v5_averaged_qualification/dev_audio.npz') as audio:
    for r in csv.DictReader(open(base/'model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')):
        x=audio[r['id']].astype(float)/32768
        k=r['lang']+('_high' if flags(x) else '_other')
        totals[k].update(clips=1,exact=int(r['reference'].split()[-1:]==r['stream_after'].split()[-1:]))
print(totals)
pcm=np.memmap(work/'pilot.pcm',dtype='<i2',mode='r')
buckets=defaultdict(list)
for i,d in enumerate(map(json.loads,(work/'pilot.jsonl').open(encoding='utf8'))):
    x=pcm[d['offset']:d['offset']+d['n']]
    high=flags(x.astype(float)/32768)
    tag=d['source']+('_high' if high else '_other')
    buckets[tag].append((i,d))
summary={k:len(v) for k,v in buckets.items()}
print(summary)
chosen=[]
for k,v in sorted(buckets.items()):
    if not k.endswith('_high'):continue
    other=buckets.get(k[:-5]+'_other',[])
    for item in v[:2]:
        chosen.append(item)
        if other:
            match=min(other,key=lambda a:abs(a[1]['n']-item[1]['n']))
            chosen.append(match);other.remove(match)
rng=np.random.default_rng(36200);rng.shuffle(chosen)
body=['<!doctype html><meta charset="utf-8"><title>Endpoint review</title><style>body{font:18px system-ui;max-width:750px;margin:auto}section{padding:15px;border-bottom:1px solid silver}</style><h1>Last-word listening check</h1><p>Listen before revealing text. Record the last word and whether the audio ends naturally, abruptly or ambiguously.</p>']
for j,(i,d) in enumerate(chosen):
    x=pcm[d['offset']:d['offset']+d['n']]
    with wave.open(str(work/f'ending{j}.wav'),'wb') as f:
        f.setparams((1,2,16000,len(x),'NONE','NONE'));f.writeframes(x.tobytes())
    body.append(f'<section>{j+1} <audio controls preload="none" src="ending{j}.wav"></audio><details><summary>Reveal reference</summary>Row {i} · '+html.escape(d['text_norm'])+'</details></section>')
(work/'endings.html').write_text(''.join(body),encoding='utf8')
(base/'phase1/ending_check.json').write_text(json.dumps(dict(replay=totals,pilot=summary,listening=len(chosen)),indent=2))
