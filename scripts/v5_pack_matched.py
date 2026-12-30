"""Assemble only the first matched 50 updates for private Kaggle execution."""
from pathlib import Path
import hashlib,zipfile,json,io
from collections import Counter
import soundfile as sf
import numpy as np
from v5_noise_mix import sha,base,report
work=Path('hf_access_test/matched')
dest=work/'inputs';dest.mkdir(exist_ok=True,parents=True)
noise=Path('hf_access_test/noise_v2')
def rows(p):
    with p.open(encoding='utf8') as f:return list(map(json.loads,f))
old={r['id'] for r in rows(Path('reports/model2_v5_pilot250/pilot.jsonl'))}
mix={m['index']:m for m in json.loads((noise/'mixes.json').read_text()) if m['index']<2400}
assert len(mix)==240
def pack(p,name):
    h=json.loads((report/name).read_text())['hashes']
    for ext in ['jsonl','pcm']:assert sha(p/f'pilot.{ext}')==h[f'pilot.{ext}']
    return rows(p/'pilot.jsonl')[:2400],np.memmap(p/'pilot.pcm',dtype='<i2',mode='r')
a,x=pack(base,'prepared_v1.json');b,y=pack(noise,'noise_v2.json')
assert len(set(d['id'] for d in a)-old)==2400
def encode(arr):
    buf=io.BytesIO();sf.write(buf,arr,16000,format='FLAC',subtype='PCM_16')
    buf.seek(0);assert np.array_equal(sf.read(buf,dtype='int16')[0],arr)
    return buf.getvalue()
with zipfile.ZipFile(dest/'matched.bin','w') as z:
    for j in range(0,2400,48):assert Counter(d['language'] for d in a[j:j+48])==dict(en=16,hi=16,**{'hi-en':16})
    for i,(d,e) in enumerate(zip(a,b,strict=True)):
        assert {**d,'digest':e['digest']}==e
        assert (d['digest']!=e['digest'])==(i in mix)
        start=d['offset'];end=start+d['n']
        if i in mix:z.writestr(f'{i}.flac',encode(y[start:end]))
    z.writestr('clean.flac',encode(x[:end]))
    for arm,data in [('clean',a),('noise',b)]:
        z.writestr(arm+'.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data),compress_type=zipfile.ZIP_DEFLATED)
    z.write('docs/V5_NOISE_V2.md','attribution.md')
    z.writestr('mixes.json',json.dumps(mix))
    lib=json.loads((noise/'library.json').read_text())
    z.writestr('sources.json',json.dumps({m['source']:lib[m['source']] for m in mix.values() if m['source'] in lib}))
meta=dict(title='stt60db-matched36450-input',id='srashtiagrawal0810/stt60db-matched36450-input',licenses=[{'name':'other'}])
(dest/'dataset-metadata.json').write_text(json.dumps(meta))
info=dict(input_hash=sha(dest/'matched.bin'),hours=end/57600000,noise=Counter(d['lang'] for d in mix.values()),fast=Counter(d['lang'] for d in mix.values() if d['fast']),matched=2400)
(report/'matched_input.json').write_text(json.dumps(info,indent=2));print(info)
