from setup_eval import *
from zipfile import ZipFile
for f,h in metrics['hashes'].items():assert sha(f)==h,f
with ZipFile(p/'original_state.zip','x',compression=8) as z:
 for f in metrics['hashes']:
  path=Path(f)
  if path.suffix in ('.csv','.py'):z.write(path,path.name)
 z.write(q/'streaming_metrics.json','streaming_metrics.json')
results=[]
with torch.inference_mode():
 for r in rows:
  if int(r['exact']):continue
  w=pcm(r);off=offline(w);st=run(w)
  assert off==json.loads(r['offline_tokens']) and st==json.loads(r['stream_tokens']) and off!=st
  assert tok.decode(off)==r['offline'] and tok.decode(st)==r['stream']
  results.append(dict(id=r['id'],seconds=len(w)/16000,offline=tok.decode(off),stream=tok.decode(st),offline_tokens=off,stream_tokens=st,pcm_hash=hashlib.sha256(w.numpy().tobytes()).hexdigest()))
  print(len(results),r['lang'],len(w),len(off),len(st))
assert len(results)==18
save('baseline.json',dict(hashes=check(),parameters=m.num_params(),archive=sha(p/'original_state.zip'),original=metrics['hashes'],mismatches=results))
