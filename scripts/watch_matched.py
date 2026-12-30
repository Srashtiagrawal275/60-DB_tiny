"""Watch only the paired job and preserve its ten checkpoints locally."""
import sys,os,time,subprocess,hashlib,json,datetime,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.chdir(root)
slug='srashtiagrawal0810/stt60db-v5-match36450'
out=Path('hf_access_test/matched/output')
out.mkdir(exist_ok=True)
journal=Path('reports/phase1/watch_matched.jsonl')
def log(status,**extra):
    event=dict(at=datetime.datetime.now().astimezone().isoformat(),job=slug,status=status,**extra)
    with journal.open('a',encoding='utf8') as f:print(json.dumps(event),file=f)
    print(event,flush=True)
def cli(*args):
    p=subprocess.run([str(root/'.venv/Scripts/python.exe'),'kaggle/matched_cli.py','kernels',*args],capture_output=True,timeout=1500)
    if p.returncode:raise RuntimeError('Kaggle '+args[0]+' failed')
    return p.stdout.decode(errors='replace')
def verify():
    idx=out/'index.jsonl'
    h=hashlib.sha256(idx.read_bytes()).hexdigest()
    logs=''.join(f.read_text(encoding='utf8',errors='replace') for f in out.glob('*.log'))
    assert re.search('MATCHED_COMPLETE'+r'\s+'+h,logs)
    rr=list(map(json.loads,idx.read_text().splitlines()))
    assert len(rr)==10 and {d['file'] for d in rr}=={f'{a}_{n}.ckpt' for a in ['clean','noise'] for n in range(36460,36501,10)}
    for d in rr:
        assert hashlib.sha256((out/d['file']).read_bytes()).hexdigest()==d['sha256']
    log('VERIFIED',sha256=h,checkpoints=len(rr))
def poll():
    status=cli('status',slug)
    state=re.search(r'KernelWorkerStatus\.([A-Z_]+)',status)[1]
    log(state)
    if state=='COMPLETE':
        if not (out/'index.jsonl').exists() or len(list(out.glob('*.ckpt')))<10:
            cli('output',slug,'-p',str(out),'-q')
        verify()
    elif state not in ('QUEUED','RUNNING','STARTING'):
        cli('output',slug,'-p',str(out),'-q')
    return state
if __name__=='__main__':
    for i in range(45 if '--monitor' in sys.argv else 1):
        try:
            if poll() not in ('QUEUED','RUNNING','STARTING'):break
        except (RuntimeError,subprocess.TimeoutExpired) as e:
            log('WATCH_ERROR',reason=type(e).__name__)
            if '--monitor' not in sys.argv:raise
        if '--monitor' in sys.argv:time.sleep(45)
