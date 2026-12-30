from static_space import *
import time
from huggingface_hub import CommitOperationAdd
from pathlib import Path
import hashlib
folder=base/'static'
names={'README.md','index.html','app.js','worker.js','ort.wasm.min.js','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm','ORT-LICENSE.txt','encoder.onnx','decoder.onnx','joiner.onnx','metadata.json','ICEFALL-LICENSE.txt'}
def update():
    files={s.rfilename:s for s in info.siblings}
    assert set(files)<=names|{'style.css','.gitattributes'}
    ops=[]
    for name in sorted(names):
        data=(folder/name).read_bytes()
        assert token.encode() not in data and b'Pranjal Dubey' not in data
        if name in files:
            f=files[name]
            if f.lfs and hashlib.sha256(data).hexdigest()==f.lfs.sha256:continue
            if hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==f.blob_id:continue
            assert name in ('README.md','index.html')
        ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(folder/name)))
    if not ops:return
    print('Files to publish',len(ops),flush=True)
    ci=api.create_commit(repo_id=repo,repo_type='space',operations=ops,parent_commit=info.sha,commit_message='Publish private 60db Model 2 V5 on-device transcription demo')
    print(ci.oid,flush=True)
try:update()
except Exception as e:
    print(type(e).__name__,str(e).replace(token,'***').split('https:')[0][:250]);sys.exit(1)
