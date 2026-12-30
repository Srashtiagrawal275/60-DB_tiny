from static_space import *
import requests,hashlib
p=base/'static'
remote={s.rfilename:s for s in info.siblings}
for f in p.iterdir():
    if f.name not in remote:print('missing',f.name);continue
    s=remote[f.name]
    if s.lfs:
        assert s.lfs.sha256==hashlib.sha256(f.read_bytes()).hexdigest(),f.name
    else:
        b=f.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==s.blob_id,f.name
    print('matched',f.name)
assert info.host=='https://60db-ai-model-2-v5-stt.static.hf.space'
for name in ['index.html','encoder.onnx','ort-wasm-simd-threaded.wasm','app.js']:
    with requests.get(info.host+'/'+name,headers={'Authorization':'Bearer '+token,'Range':'bytes=0-255'},stream=True,allow_redirects=False,timeout=30) as r:
        print(name,r.status_code,r.headers.get('content-type'),next(r.iter_content(128),b'')==(p/name).read_bytes()[:128])
