from pathlib import Path
import json, io
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
from ivr_metadata import cache

root=Path('D:/STT-60db-data')
def envelope(x,sr):
    if x.ndim==2: x=x.mean(axis=1)
    n=sr//50
    x=x[:len(x)//n*n].reshape(-1,n)
    return np.log(1e-6+np.mean(x*x,axis=1))
def corr(a,b):
    n=min(len(a),len(b))
    return float(np.corrcoef(a[:n],b[:n])[0,1])
meta=json.loads((cache/'test-00000-of-00002.json').read_text())
keys={Path(d['p']).stem.removesuffix('_enhanced'):i for i,d in enumerate(meta)}
pairs={}
for p in (root/'raw/hi_indicvoices/hindi').glob('train*.parquet'):
    for i,d in enumerate(pq.ParquetFile(p).read(columns=['audio_filepath.path']).to_pylist()):
        k=Path(d['audio_filepath']['path']).stem
        if k in keys:pairs[f'hi_indicvoices:hindi/{p.name}:{i}']=keys[k]
with open('data/manifests/model2_v5_train_manual_filtered.jsonl',encoding='utf8') as f:
    matches={pairs[d['id']]:d for l in f if 'hi_indicvoices:' in l for d in [json.loads(l)] if d['id'] in pairs}
pcm=np.memmap(root/'packed/v1_train.pcm',dtype='<i2',mode='r')
arr=pq.ParquetFile('hf_access_test/Hindi/test-00000-of-00002.parquet').read(columns=['audio.bytes']).column(0)
original=[];restored=[]
for i,d in matches.items():
    assert d['pcm_set']=='v1_train'
    x,sr=sf.read(io.BytesIO(arr[i].as_py()['bytes']))
    y=pcm[d['offset']:d['offset']+d['n']].astype(float)/32768
    assert abs(len(x)/sr-len(y)/16000)<.1
    original.append(envelope(y,16000));restored.append(envelope(x,sr))
matched=[corr(x,y) for x,y in zip(original,restored)]
other=[corr(x,y) for i,x in enumerate(original) for j,y in enumerate(restored) if i!=j]
print(len(matched),np.round(matched,3),np.median(matched),len(other),np.median(other))
def lagged(x,y):
    return max((corr(x[max(0,i):],y[max(0,-i):]),i) for i in range(-min(25,len(y)//3),min(25,len(x)//3)+1))
print([(round(v,3),i) for v,i in map(lagged,original,restored)])
print(np.median([lagged(x,y)[0] for i,x in enumerate(original) for j,y in enumerate(restored) if i!=j]))


