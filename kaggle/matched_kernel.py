"""Kaggle private paired job. Isolated processes share only read-only inputs."""
import sys,subprocess,tempfile,hashlib,os,json,zipfile,io,base64,shutil
from pathlib import Path
import torch,torchaudio,numpy as np,soundfile as sf
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def unpack(root,path):
    assert sha(path)=='INPUT_HASH'
    (root/'input.sha').write_text(sha(path))
    with zipfile.ZipFile(path) as z:
        def audio(name):
            x,sr=sf.read(io.BytesIO(z.read(name)),dtype='int16')
            assert sr==16000 and x.ndim==1
            return x
        x=audio('clean.flac')
        dirty={m['index'] for m in json.loads(z.read('mixes.json')).values()}
        assert len(dirty)==240
        ids=[]
        for arm in ['clean','noise']:
            data=z.read(arm+'.jsonl')
            rows=list(map(json.loads,data.splitlines()))
            assert len(rows)==2400
            ids.append([r['id'] for r in rows])
            (root/(arm+'.jsonl')).write_bytes(data)
            with (root/(arm+'.pcm')).open('xb') as dst:
                for i,d in enumerate(rows):
                    a=d['offset'];n=d['n']
                    y=audio(str(i)+'.flac') if arm=='noise' and i in dirty else x[a:a+n]
                    assert dst.tell()==a*2 and len(y)==n and hashlib.blake2b(y,digest_size=16).hexdigest()==d['digest']
                    dst.write(y.tobytes())
        assert ids[0]==ids[1] and len(set(ids[0]))==2400
def main():
    assert torch.cuda.device_count()>=1 and hasattr(torchaudio.functional,'rnnt_loss')
    out=Path('/kaggle/working');inp=Path('/kaggle/input')
    print('GPUs', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],flush=True)
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        q=next(inp.rglob('q2inputs.bin'))
        assert sha(q)=='f0d6d6374ea829e599b64217bde07b3803922b0de64ce0528f2cb8673fbaa736'
        zipfile.ZipFile(q).extractall(root)
        zipfile.ZipFile(io.BytesIO(base64.b64decode('PAYLOAD'))).extractall(root)
        parent=next(inp.rglob('model2_v5_p250_u036450.ckpt'))
        shutil.copyfile(parent,root/'parent.ckpt')
        unpack(root,next(inp.rglob('matched.bin')))
        print('Paired inputs verified',flush=True)
        def launch(arm,gpu):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1')
            return subprocess.Popen([sys.executable,'-m','scripts.v5_matched_arm',arm],cwd=root,env=env)
        arms=['clean','noise']
        if torch.cuda.device_count()>1:
            procs=[launch(arm,i) for i,arm in enumerate(arms)]
            assert [p.wait() for p in procs]==[0,0]
        else:
            for arm in arms:assert launch(arm,0).wait()==0
        def records(name):return list(map(json.loads,(out/name).read_text().splitlines()))
        a,b=[records(arm+'.jsonl') for arm in arms]
        assert len(a)==len(b)==50
        for x,y in zip(a,b):
            assert all(x[k]==y[k] for k in ['step','seconds','lr','update'])
        with (out/'index.jsonl').open('x') as f:
            for arm in arms:
                rr=records(arm+'_index.jsonl')
                assert [r['step'] for r in rr]==[10,20,30,40,50]
                for r in rr:
                    assert sha(out/r['file'])==r['sha256']
                    print(json.dumps(r),file=f)
        print('MATCHED_COMPLETE',sha(out/'index.jsonl'),flush=True)
if __name__=='__main__':main()
