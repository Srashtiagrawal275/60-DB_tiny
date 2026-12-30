"""Construct an original-label, source-checked, speaker-diverse training pilot."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib,json,random
import numpy as np

base=Path('D:/STT-60db-data/packed')
manifest=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
def read(path):
    with open(path,encoding='utf8') as f:
        yield from map(json.loads,f)

held=list(read('experiments/v5/v5_dev_vaani.jsonl'))
groups={r['group'] for r in held}
ids={r['id'] for r in held}
by_pack=defaultdict(dict)
stats=Counter()
for r in read(manifest):
    assert r['id'] not in ids and r['group'] not in groups
    by_pack[base/r['pcm_set']][r['id']]=r
    stats[r['language']]+=r['n']
print({k:v/57600000 for k,v in stats.items()})
pool=defaultdict(list)
rng=random.Random(36200)
for pack,items in by_pack.items():
    for src in read(pack.with_suffix('.jsonl')):
        r=items.get(src['id'])
        if not r or not 32000<=r['n']<=128000:continue
        if any(src.get(k)!=r[k] for k in ('offset','n','raw_text','text')):continue
        if not r['raw_text'] or not r['text'] or r['text']!=r['text_orig']:continue
        pool[r['language']].append(r)
    del items
by_pack.clear()
clips=[]
seen=set()
for lang,items in sorted(pool.items()):
    rng.shuffle(items)
    pcm={}
    scanned=0
    for r in items:
        if r['group'] in seen:continue
        key=r['pcm_set']
        if key not in pcm:pcm[key]=np.memmap(base/(key+'.pcm'),mode='r',dtype='<i2')
        x=pcm[key][r['offset']:r['offset']+r['n']]
        assert len(x)==r['n']
        scanned+=1
        db=20*np.log10(1e-9+np.sqrt(np.mean((x.astype(float)/32768)**2)))
        rail=float(np.mean(abs(x.astype(float))>=32767))
        if db < -55 or rail>.01:continue
        seen.add(r['group'])
        clips.append(dict(r,rms_dbfs=db,rail=rail,pcm_sha256=hashlib.sha256(x).hexdigest()))
        if sum(c['language']==lang for c in clips)==256:break
    print(lang,len(items),scanned)
assert Counter(c['language'] for c in clips)=={'en':256,'hi':256,'hi-en':256}
assert len({c['pcm_sha256'] for c in clips})==len(clips)
with open('reports/original_pilot.jsonl','w',encoding='utf8') as f:
    for r in clips:f.write(json.dumps(r,ensure_ascii=False)+'\n')
