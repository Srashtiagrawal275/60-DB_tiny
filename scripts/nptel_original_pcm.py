import io,numpy as np,soundfile as sf
from nptel_source_audit import *
maps={};diff={}
for f in sorted(Path('D:/STT-60db-data/raw/en_nptel/En-Indic').glob('*.parquet')):
 i=0
 for batch in pq.ParquetFile(f).iter_batches(batch_size=128,columns=['chunked_audio_filepath']):
  for obj in batch.column(0).to_pylist():
   k=f'en_nptel:En-Indic/{f.name}:{i}';i+=1
   if k not in pool:continue
   r=pool[k];path=r['pcm_set']+'.pcm'
   if path not in maps:maps[path]=np.memmap(path,dtype='<i2',mode='r')
   a=maps[path][r['offset']:r['offset']+r['n']]
   x,sr=sf.read(io.BytesIO(obj['bytes']),dtype='float32',always_2d=True)
   assert sr==16000
   b=np.clip(np.round(x.mean(1)*32767.),-32768,32767).astype('<i2')
   diff[k]=int(np.max(np.abs(a.astype('int32')-b))) if len(a)==len(b) else -1
 print(f.name,len(diff),collections.Counter(diff.values()).most_common(3),flush=True)
assert diff.keys()==pool.keys()
(p/'audio_diff.json').write_text(json.dumps(diff))
