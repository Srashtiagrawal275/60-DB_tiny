"""Package Q2 into a private Kaggle notebook without publishing or starting a job."""
from pathlib import Path
import json,zipfile,io,base64,hashlib
root=Path(__file__).resolve().parents[1]
q=root/'kaggle/build_v5/q2'
out=q/'kernel_v3';out.mkdir(exist_ok=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    paths=list((root/'src').rglob('*.py'))+[root/p for p in ['configs/model2_v5_q2.yaml','tokenizers/cp_test4_v1.json','scripts/v5_q2_device_v3.py','scripts/m2_cleanup_proposal.py','scripts/v5_r1_data.py','src/models/zipformer2/LICENSE']]
    for p in paths:z.write(p,p.relative_to(root).as_posix())
    z.writestr('scripts/__init__.py','')
payload=base64.b64encode(buf.getvalue()).decode()
digest=hashlib.sha256((q/'data/q2inputs.bin').read_bytes()).hexdigest()
code="""import os,sys,subprocess,base64,zipfile,io,hashlib,tempfile,json,shutil
from pathlib import Path
import torch,torchaudio,yaml
print(torch.__version__,torchaudio.__version__,[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
assert hasattr(torchaudio.functional,'rnnt_loss')
src=next(Path('/kaggle/input').rglob('q2inputs.bin'))
assert hashlib.sha256(src.read_bytes()).hexdigest()=='INPUT_HASH'
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    zipfile.ZipFile(io.BytesIO(base64.b64decode('CODE_ZIP'))).extractall(base)
    zipfile.ZipFile(src).extractall(base)
    cfg=yaml.safe_load((base/'configs/model2_v5_q2.yaml').read_text(encoding='utf-8-sig'))
    assert cfg['full_training'] is False and cfg['qualification']['max_updates_per_arm']==2
    for p,sha in [('qual.jsonl',cfg['sampling']['index_sha256']),('tokenizers/cp_test4_v1.json',cfg['tokenizer']['sha256']),('scripts/m2_cleanup_proposal.py',cfg['normalization']['sha256'])]:
        assert hashlib.sha256((base/p).read_bytes()).hexdigest()==sha,p
    for world in [2,1]:
        cmd=[sys.executable,'-u','-m','scripts.v5_q2_device_v3'] if world==1 else [sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2','-m','scripts.v5_q2_device_v3']
        proc=subprocess.run(cmd,cwd=base,env={**os.environ,'OMP_NUM_THREADS':'2','PYTHONUNBUFFERED':'1','NCCL_P2P_DISABLE':'1'},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
        print(proc.stdout[-5000:])
        Path(f'/kaggle/working/q2-{world}.log').write_text(proc.stdout)
        proc.check_returncode()
        shutil.copyfile(base/f'result{world}.json',f'/kaggle/working/result{world}.json')
    shutil.copyfile(base/'telemetry.json','/kaggle/working/telemetry.json')
    checks=cfg['qualification_checks']
    for row in json.loads((base/'result1.json').read_text()):
        assert row['loss_diff']<=checks['max_absolute_loss_difference'],row
        assert row['relative_grad_error']<=checks['max_relative_gradient_l2_difference'],row
        assert row['relative_update_error']<=checks['max_relative_cumulative_update_l2_difference'],row
    print('Q2_COMPLETE')
""".replace('INPUT_HASH',digest).replace('CODE_ZIP',payload)
compile(code,'q2','exec')
nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=code.splitlines(True))],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=4)
(out/'q2.ipynb').write_text(json.dumps(nb))
user='srashtiagrawal0810'
(out/'kernel-metadata.json').write_text(json.dumps(dict(id=user+'/stt60db-v5-q2',title='stt60db-v5-q2',code_file='q2.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=False,dataset_sources=[user+'/stt60db-v5-q2-inputs'],competition_sources=[],kernel_sources=[]),indent=2))
print(len(code),digest)

