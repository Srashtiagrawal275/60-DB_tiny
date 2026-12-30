import subprocess,sys,time,json,datetime,re
from pathlib import Path
slug='srashtiagrawal0810/stt60db-whisper-all-v1'
out=Path('hf_access_test/whisper_all')/sys.argv[1]
out.mkdir(exist_ok=True)
def cli(*args):
 p=subprocess.run(['.venv/Scripts/python.exe','kaggle/matched_cli.py','kernels',*args],capture_output=True,timeout=1200)
 if p.returncode:raise RuntimeError('Kaggle CLI '+args[0]+' failed')
 return p.stdout.decode(errors='replace')
for i in range(600):
 try:
  state=re.search(r'KernelWorkerStatus\.([A-Z_]+)',cli('status',slug))[1]
  rec=[datetime.datetime.now().isoformat(),state]
  print(rec,flush=True)
  with (out/'watch.jsonl').open('a') as f:print(json.dumps(rec),file=f)
  if state not in ['RUNNING','QUEUED','STARTING']:
   cli('output',slug,'-p',str(out),'-q')
   print('parts',len(list(out.glob('part*.jsonl'))),flush=True)
   break
 except (RuntimeError,subprocess.TimeoutExpired) as e:print(type(e).__name__,flush=True)
 time.sleep(60)
