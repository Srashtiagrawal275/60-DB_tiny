import json,hashlib,numpy as np
from pathlib import Path
root=Path('hf_access_test/whisper_all')
out=root/'inputs';out.mkdir(exist_ok=True,parents=True)
maps={}
def rows(f):
 with open(f,encoding='utf8') as stream:yield from map(json.loads,stream)
def digest(x):return hashlib.blake2b(x,digest_size=16).hexdigest()
if __name__=='__main__':
 f=Path('hf_access_test/finetune_v1/full.jsonl')
 assert hashlib.sha256(f.read_bytes()).hexdigest()=='039291019807ad50e18a68ff9cabd00758e6f63a40c96c23634a252a433144d9'
 d={}
 for r in rows(f):
  path=r['pcm_set']+'.pcm'
  if path not in maps:maps[path]=np.memmap(path,mode='r',dtype='<i2')
  x=maps[path][r['offset']:r['offset']+r['n']]
  assert len(x)==r['n']
  d[digest(r['id'].encode())]=[digest(x),r['language'],len(x)]
 assert len(d)==176975
 (out/'plan.bin').write_bytes(json.dumps(d,separators=(',',':')).encode())
 slug='stt60db-whisper-verify-v1'
 (out/'dataset-metadata.json').write_text(json.dumps(dict(title=slug,id='srashtiagrawal0810/'+slug,licenses=[dict(name='other')])))
 print(len(d),max(a[2] for a in d.values())/16000)
