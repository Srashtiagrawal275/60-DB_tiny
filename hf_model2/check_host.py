from static_space import *
import requests,concurrent.futures
assert info.host=='https://60db-ai-model-2-v5-stt.static.hf.space'
def check(name):
    try:
        headers={'Authorization':'Bearer '+token}
        if name!='index.html':headers['Range']='bytes=0-255'
        with requests.get(info.host+'/'+name,headers=headers,stream=True,timeout=35) as r:
            if name=='index.html':
                ok=b'Turn speech into text' in r.content and b'app.js' in r.content
            else:ok=next(r.iter_content(128),b'')==(base/'static'/name).read_bytes()[:128]
            print(name,r.status_code,r.headers.get('content-type'),ok,flush=True)
    except Exception as e:print(name,type(e).__name__)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(check,['index.html','encoder.onnx','decoder.onnx','joiner.onnx','metadata.json','ort-wasm-simd-threaded.wasm','ort-wasm-simd-threaded.mjs','worker.js','ort.wasm.min.js']))
