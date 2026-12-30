"""Public artifact staging. Only fetch into a separate directory outside the checkout."""
from pathlib import Path
import urllib.request as url,sys,json,hashlib,concurrent.futures,struct,math
dest=Path(sys.argv[1]).resolve()
assert not dest.is_relative_to(Path(__file__).resolve().parents[2])
dest.mkdir(exist_ok=True)
hf='https://huggingface.co/TelegramMessenger/TinyASR/'
rev='7a22af6ecb5b28aab96afb92be6b528b079a4d7d'
commit='b73ffea21edba35461d3d651cb6f12960325fe7a'
gh='https://raw.githubusercontent.com/dkaraush/tinyasr/'+commit+'/'
def get(n,u):
    f=dest/n
    if not f.exists():
        b=url.urlopen(u,timeout=90).read()
        with f.open('xb') as w:w.write(b)
    return f.read_bytes()
meta=json.loads(get('meta.json','https://huggingface.co/api/models/TelegramMessenger/TinyASR/revision/'+rev+'?blobs=true'))
tree=json.loads(get('tree.json','https://api.github.com/repos/dkaraush/tinyasr/git/trees/'+commit+'?recursive=1'))
assert meta['sha']==rev and tree['sha']==commit
models={r['rfilename'].split('/')[-1]:r for r in meta['siblings'] if r['rfilename'].startswith('models/') and r['rfilename'].endswith('.tzf.gz')}
def fetch(n):
    name=n.split('.')[0]
    try:
        c=json.loads(get(name+'.json',hf+'raw/'+rev+'/checkpoints/float32/'+name+'/config.json'))
        print(name,c['architecture'],flush=True)
    except Exception as e:print(n,e,flush=True)
for path in ['web/tinyasr.wasm','web/index.html','web/wasm/src/lib.rs','README.md','LICENSE','include/tinyasr.h','src/session.rs','src/model.rs','src/file.rs','src/lib.rs']:
    b=get('wasm.rs' if 'wasm/src' in path else path.split('/')[-1],gh+path)
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+bytes([0])+b).hexdigest()==next(r['sha'] for r in tree['tree'] if r['path']==path)
for n in ['hi-mr-ur.tzf.gz','en-ru-uk.tzf.gz','silero_vad.onnx.gz']:
    assert hashlib.sha256(get(n,hf+'resolve/'+rev+'/models/'+n)).hexdigest()==next(r['lfs']['sha256'] for r in meta['siblings'] if r['rfilename']=='models/'+n)
with concurrent.futures.ThreadPoolExecutor(4) as p:list(p.map(fetch,models))
for name,file in [('hi-mr-ur','model.dequantized.safetensors'),('en-ru-uk','model.safetensors')]:
    try:
        req=url.Request(hf+'resolve/'+rev+'/checkpoints/float32/'+name+'/'+file,headers={'Range':'bytes=0-524287'})
        with url.urlopen(req,timeout=40) as response:
            n=struct.unpack('<Q',response.read(8))[0];assert n<524280
            h=json.loads(response.read(n));h.pop('__metadata__',None)
            print(name,len(h),sum(math.prod(v['shape']) for v in h.values()),list(h)[:3])
            if not (dest/(name+'.header')).exists():(dest/(name+'.header')).write_text(json.dumps(h))
    except Exception as e:print(name,repr(e))
