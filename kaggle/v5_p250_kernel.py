"""One private Kaggle job. No full-run code path or submission on import."""
import io,json,os,hashlib,zipfile,tempfile,base64,sys,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import torch,torchaudio,yaml,soundfile as sf,pyarrow.parquet as pq
from huggingface_hub import HfApi,hf_hub_download
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
assert hasattr(torchaudio.functional,'rnnt_loss')
print('Environment',torch.__version__,torchaudio.__version__,[torch.cuda.get_device_name(i) for i in range(2)])
out=Path('/kaggle/working')
assert not (out/'pilot.jsonl').exists() and not (out/'model2_v5_p250_u036450.ckpt').exists()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    zipfile.ZipFile(io.BytesIO(base64.b64decode('PAYLOAD'))).extractall(root)
    q=next(Path('/kaggle/input').rglob('q2inputs.bin'))
    assert sha(q)=='f0d6d6374ea829e599b64217bde07b3803922b0de64ce0528f2cb8673fbaa736'
    zipfile.ZipFile(q).extractall(root)
    cfg=root/'configs/model2_v5_q2.yaml'
    assert sha(cfg)=='34b3e48a1df3b390ae2e79c5fafcc0c9555874702df4e9e193dcef19e54368cf'
    config=yaml.safe_load(cfg.read_text(encoding='utf-8-sig'))
    for key in ['weights','continuation','tokenizer','normalization']:
        rec=config[key];p=Path(rec.get('file') or rec['implementation'])
        assert sha(root/(p.name if key in ['weights','continuation'] else p))==rec['sha256']
    plan=root/'selection.jsonl'
    expected='dc4c78edcae97e22239343cb7dfad85fea78795c31d41d17c8143c721c03d416'
    clips=[json.loads(x) for x in plan.read_text().splitlines()]
    by={d['id']:d for d in clips}
    assert len(by)==len(clips)==12000
    assert list(by)[:96]==[json.loads(s)['id'] for s in (root/'qual.jsonl').read_text().splitlines()]
    repo='srashti0810/60-db-tiny';rev='7f0f00dfa351ebb6d64376111121940b2fab3d08'
    token=next(Path('/kaggle/input').rglob('hf_token.txt')).read_text().strip()
    fs=HfApi(token=token).list_repo_files(repo,repo_type='dataset',revision=rev)
    files=sorted(n for n in fs if n.startswith(('v4/pilot/','v4/rest/')) and n.endswith('.parquet'))
    assert len(files)==57
    def fetch(name):
        f=hf_hub_download(repo,name,repo_type='dataset',revision=rev,cache_dir=str(root/'cache'),token=token)
        found={}
        for block in pq.ParquetFile(f).iter_batches(batch_size=128,columns=['id','audio']):
            for k,a in zip(block.column(0).to_pylist(),block.column(1).to_pylist()):
                if k not in by:continue
                x,sr=sf.read(io.BytesIO(a['bytes']),dtype='int16')
                assert sr==16000 and x.ndim==1 and len(x)==by[k]['n'] and k not in found
                b=x.astype('<i2',copy=False).tobytes()
                by[k]['digest']=hashlib.blake2b(b,digest_size=16).hexdigest()
                found[k]=b
        return found
    with (root/'pilot.pcm').open('xb') as pcm,ThreadPoolExecutor(5) as pool:
        for j,found in enumerate(pool.map(fetch,files)):
            for k,b in found.items():
                assert 'offset' not in by[k]
                by[k]['offset']=pcm.tell()//2;pcm.write(b)
            if j%5==0:print('Verified shards',j+1,flush=True)
    reconstructed=''.join(json.dumps({k:v for k,v in d.items() if k!='offset'},ensure_ascii=False,separators=(',',':'))+'\n' for d in clips)
    assert hashlib.sha256(reconstructed.encode()).hexdigest()==expected
    with (root/'pilot.jsonl').open('x') as fp:
        for d in clips:
            assert 'offset' in d
            d['text']=d['text_orig'];fp.write(json.dumps(d)+'\n')
    print('Verified 12000 unique PCM slices. Starting bounded pilot.',flush=True)
    cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2','-m','scripts.v5_p250_device']
    subprocess.run(cmd,cwd=root,check=True,env={**os.environ,'OMP_NUM_THREADS':'2','PYTHONUNBUFFERED':'1','NCCL_P2P_DISABLE':'1'})
    print('PILOT_COMPLETE',flush=True)
