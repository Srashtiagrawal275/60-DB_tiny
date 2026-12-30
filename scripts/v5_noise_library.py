"""Pin and extract MUSAN FreeSound only. Run with system Python."""
import hashlib,io,json
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
p=Path('hf_access_test/noise_v1/musan')
rev='76f9882cfa4475efe11508ac9aa32722f84ca5b7'
expected=['311b97d205ffda65a88ec8daacb7ddfe039512dff13e949f9f1b81793c65d560','8178d69f8b052c5986c0a7d30c0f718885132a1c7cdae97a7c8f1a3e2523972c']
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha((p/'LICENSE').read_bytes())=='2976652933421a46f0d2099811529973adc385113b21802cc7b5c764829a672d'
seen={sha(sf.read(f,dtype='int16')[0].astype('<i2').tobytes()) for f in Path('data/demand_eval').glob('*.wav')}
assert len(seen)==2
rows=[]
with (p/'library.pcm').open('wb') as out:
    for i,digest in enumerate(expected):
        file=p/f'train-{i:05}-of-00002.parquet'
        assert sha(file.read_bytes())==digest
        for block in pq.ParquetFile(file).iter_batches(batch_size=12):
            for r in block.to_pylist():
                if r['source']!='free-sound':continue
                assert r['path'].startswith('noise/free-sound/') and r['label']==2
                x,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='int16')
                assert sr==16000 and x.ndim==1
                b=x.astype('<i2').tobytes()
                if sha(b) in seen:continue
                seen.add(sha(b))
                rows.append(dict(path=r['path'],offset=out.tell()//2,n=len(x),hash=sha(b)))
                out.write(b)
(p/'library.json').write_text(json.dumps(rows))
print('Unique',len(rows),sum(r['n'] for r in rows)/57600000)
