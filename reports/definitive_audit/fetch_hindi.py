from pathlib import Path
import json,requests,hashlib,time
p=Path('hf_access_test/definitive')
repo='theainerd/Wav2Vec2-large-xlsr-hindi'
meta=requests.get('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=30).json()
print(meta['sha'],[x['rfilename'] for x in meta['siblings']][:20],flush=True)
(p/'meta.json').write_text(json.dumps(meta))
for rec in sorted(meta['siblings'],key=lambda r:r['size']):
 n=rec['rfilename']
 if n not in ['model.safetensors','config.json','preprocessor_config.json','vocab.json','tokenizer_config.json','special_tokens_map.json']:continue
 for attempt in range(3):
  try:
   f=p/n
   with requests.get('https://huggingface.co/'+repo+'/resolve/'+meta['sha']+'/'+n+'?download=true',stream=True,timeout=90) as resp:
    print(n,resp.status_code,flush=True);resp.raise_for_status()
    h=hashlib.sha256()
    with f.open('wb') as out:
     for b in resp.iter_content(1048576):h.update(b);out.write(b)
   assert f.stat().st_size==rec['size']
   if 'lfs' in rec:assert h.hexdigest()==rec['lfs']['sha256']
   break
  except Exception as e:print(type(e).__name__,flush=True);time.sleep(3)
 else:raise RuntimeError(n)
