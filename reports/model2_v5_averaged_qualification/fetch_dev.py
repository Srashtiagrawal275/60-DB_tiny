import io,json,hashlib,requests,numpy as np,soundfile as sf,pyarrow.parquet as pq
from pathlib import Path
from dotenv import dotenv_values
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).parent
rev='7f0f00dfa351ebb6d64376111121940b2fab3d08'
repo='srashti0810/60-db-tiny'
headers={'Authorization':'Bearer '+dotenv_values('.env')['HF_TOKEN']}
meta={v['id']:v for v in map(json.loads,open('experiments/v5/v5_dev_vaani.jsonl',encoding='utf8'))}
info=requests.get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true',headers=headers,timeout=40)
assert info.ok,info.status_code
targets=[d for d in info.json()['siblings'] if d['rfilename'].startswith('v5/vaani_add/dev-')]
assert len(targets)==8
def read(d):
 path=d['rfilename']
 for _ in range(3):
  try:
   res=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}',headers=headers,timeout=90)
   if res.ok:break
  except requests.RequestException:pass
 else:raise RuntimeError(path)
 h=hashlib.sha256(res.content).hexdigest()
 assert h==d['lfs']['sha256']
 result={}
 for r in pq.read_table(io.BytesIO(res.content)).to_pylist():
  m=meta[r['id']]
  assert m['group']==r['speaker'] and all(m[k]==r[k] for k in ['language','source','text','raw_text'])
  x,s=sf.read(io.BytesIO(r['audio']['bytes']),dtype='int16')
  assert x.ndim==1 and s==16000 and len(x)==m['n']
  result[r['id']]=x
 print(path,len(result),flush=True)
 return h,result
allx={};hs={}
with ThreadPoolExecutor(3) as pool:
 for d,(h,z) in zip(targets,pool.map(read,targets)):
  hs[d['rfilename']]=h;assert not set(allx)&set(z);allx.update(z)
assert set(allx)==set(meta)
with (p/'dev_audio.npz').open('xb') as fp:np.savez(fp,**allx)
with (p/'dev_shards.json').open('x') as fp:json.dump(dict(revision=rev,repo=repo,sha256=hs),fp,indent=2)
