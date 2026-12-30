from pathlib import Path
import hashlib,json,base64,runpy
root=Path('hf_access_test/whisper_all')
dst=root/'kernel';dst.mkdir(exist_ok=True)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
m=runpy.run_path('hf_access_test/audit_deps/faster_whisper/feature_extractor.py')['FeatureExtractor']().mel_filters
h={f.name:sha(f) for f in Path('hf_access_test/whisper_small').glob('*') if f.is_file()}
code=Path('kaggle/whisper_verify.py').read_text(encoding='utf-8-sig').replace('MELDATA',base64.b64encode(m.tobytes()).decode()).replace('WEIGHTHASH',repr(h)).replace('PLANHASH',sha(root/'inputs/plan.bin'))
compile(code,'kernel','exec')
nb=json.loads(Path('kaggle/build_v5/p250/pilot.ipynb').read_text())
nb['cells']=nb['cells'][:1]
bootstrap="""import os,sys,subprocess,tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as t:
    root=Path(t)
    libs=[p for item in sys.path if item for p in Path(item).glob('nvidia/*/lib') if p.is_dir()]
    missing=[]
    for soname,pkg in [('libcublas.so.12','nvidia-cublas-cu12==12.4.5.8'),('libcudart.so.12','nvidia-cuda-runtime-cu12==12.4.127'),('libcudnn.so.9','nvidia-cudnn-cu12==9.1.0.70')]:
        if not any((p/soname).exists() for p in libs):missing.append(pkg)
    print('Preparing GPU dependencies',missing,flush=True)
    if missing:
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','-q','--target',t,*missing],check=True)
    paths=[str(p) for p in root.glob('nvidia/*/lib')]+[str(p) for p in libs]+[os.getenv('LD_LIBRARY_PATH','')]
    env=dict(os.environ,LD_LIBRARY_PATH=':'.join(paths))
    script=root/'verify.py'
    script.write_text("""+repr(code)+""")
    subprocess.run([sys.executable,'-u',str(script)],env=env,check=True)
"""
compile(bootstrap,'bootstrap','exec')
nb['cells'][0].update(source=bootstrap.splitlines(True),outputs=[],execution_count=None)
(dst/'pilot.ipynb').write_text(json.dumps(nb))
meta=json.loads(Path('kaggle/build_v5/p250/kernel-metadata.json').read_text())
u='srashtiagrawal0810/'
slug='stt60db-whisper-all-v1'
meta.update(id=u+slug,title=slug,dataset_sources=[u+'stt60db-whisper-verify-v1',u+'stt60db-hfkey'])
assert meta['is_private'] and meta['enable_gpu']
(dst/'kernel-metadata.json').write_text(json.dumps(meta))
