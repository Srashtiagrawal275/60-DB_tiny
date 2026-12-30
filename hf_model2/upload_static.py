from static_space import *
from huggingface_hub import CommitOperationAdd
import hashlib
p=base/'static'
def publish():
    names=['encoder.onnx','decoder.onnx','joiner.onnx','metadata.json','ICEFALL-LICENSE.txt'] if sys.argv[1]=='weights' else ['app.js','worker.js','ort.wasm.min.js','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm','ORT-LICENSE.txt','README.md','index.html']
    if sys.argv[1]=='weights':assert set(s.rfilename for s in info.siblings)=={'.gitattributes','README.md','index.html','style.css'}
    else: assert 'encoder.onnx' in [s.rfilename for s in info.siblings]
    ops=[]
    for name in names:
        data=(p/name).read_bytes()
        assert token.encode() not in data and b'Pranjal Dubey' not in data
        ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(p/name)))
    print('Uploading',names,flush=True)
    ci=api.create_commit(repo_id=repo,repo_type='space',operations=ops,parent_commit=info.sha,commit_message='Add Model 2 V5 browser '+sys.argv[1])
    print(ci.oid)
try:publish()
except Exception as e:
    print(type(e).__name__,str(e).replace(token,'***').split('https:')[0][:250]);sys.exit(1)
