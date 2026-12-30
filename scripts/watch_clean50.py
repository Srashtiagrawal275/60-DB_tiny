"""Single private Kaggle poll. No submission, cancellation or training."""
from pathlib import Path
import datetime,subprocess,re,json,hashlib,sys,os,shutil,tempfile
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
slug='srashtiagrawal0810/stt60db-v5-clean50'
store=Path('hf_access_test/finetune_v1')
journal=Path('reports/phase1/kaggle_watch.jsonl')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    return h.hexdigest()
def cli(*args):
    p=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'kaggle/kg.py','kernels',*args],capture_output=True,timeout=360)
    if p.returncode:raise RuntimeError('Kaggle '+args[0]+' failed with exit '+str(p.returncode))
    return p.stdout.decode(errors='replace')
def record(status,**fields):
    event=dict(at=datetime.datetime.now().astimezone().isoformat(),job=slug,status=status,**fields)
    with journal.open('a',encoding='utf8') as f:print(json.dumps(event),file=f)
    print(json.dumps(event))
def main():
    status=cli('status',slug)
    m=re.search(r'KernelWorkerStatus\.([A-Z_]+)',status)
    if not m:raise ValueError('Unknown status format')
    state=m[1]
    if state!='COMPLETE':
        record(state);return
    dest=store/'pilot_step_50.ckpt'
    if journal.exists():
        for l in journal.read_text().splitlines()[::-1]:
            event=json.loads(l)
            if event.get('status')=='VERIFIED' and dest.exists() and sha(dest)==event['sha256']:
                print('Already verified',event['sha256']);return
    incoming=store/'kaggle50_output';incoming.mkdir(exist_ok=True)
    cli('output',slug,'-p',str(incoming),'-q')
    logs='\n'.join(p.read_text(encoding='utf8',errors='replace') for p in incoming.glob('*.log'))
    for extra in incoming.glob('pilot_step_*.ckpt'):
        step=int(extra.stem.split('_')[-1])
        if step==50:continue
        if not 0<step<50:raise ValueError('Unexpected checkpoint step')
        digest=sha(extra)
        if not re.search('CHECKPOINT'+r'\s+'+digest+r'\s+'+str(36200+step)+r'\b',logs):
            raise ValueError('Unverified intermediate checkpoint')
        target=store/extra.name
        if target.exists():
            if sha(target)!=digest:raise ValueError('Checkpoint conflict')
        else:shutil.copyfile(extra,target)
    found=re.search(r'CHECKPOINT\s+([0-9a-f]{64})\s+36250',logs)
    file=incoming/dest.name
    if not found or not file.is_file() or sha(file)!=found[1]:raise ValueError('Missing output or Kaggle hash mismatch; inspect private download')
    import torch
    obj=torch.load(file,map_location='cpu',weights_only=True)
    assert obj['version']=='v5-r1' and obj['state']['update']==36250 and obj['state']['cursor']==50
    assert obj['state']['plan']==sha(Path('reports/phase1/prepared_v1.json'))
    assert all(obj[k] for k in ['model','opt','sched','scaler'])
    assert all(torch.isfinite(v).all() for v in obj['model'].values() if torch.is_tensor(v))
    if dest.exists():
        if sha(dest)!=found[1]:raise ValueError('Existing checkpoint differs, preserving both')
    else:
        with dest.open('xb') as f,file.open('rb') as source:
            shutil.copyfileobj(source,f)
        assert sha(dest)==found[1]
    record('VERIFIED',sha256=found[1],step=50,update=36250)
if __name__=='__main__':
    try:main()
    except Exception as e:
        record('WATCH_ERROR',error=type(e).__name__)
        raise
