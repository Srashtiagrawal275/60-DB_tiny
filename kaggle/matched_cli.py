"""Kaggle CLI for the private comparison with retries for connection establishment only."""
import os,sys,requests
from pathlib import Path
from urllib3.util.retry import Retry
for line in Path('.env').read_text(encoding='utf8').splitlines():
    k,sep,v=line.partition('=')
    if sep and k.strip().startswith('KAGGLE_') and v.strip():os.environ[k.strip()]=v.strip().strip('"').strip("'")
original=requests.adapters.HTTPAdapter.send
def send(self,request,**kw):
    if not kw.get('timeout'):kw['timeout']=(8,300)
    self.max_retries=Retry(total=6,connect=6,read=0,status=0,other=0,backoff_factor=.3)
    return original(self,request,**kw)
requests.adapters.HTTPAdapter.send=send
if sys.argv[1:3]==['datasets','create']:
    os.chdir('hf_access_test/whisper_all' if '--whisper-plan' in sys.argv else 'hf_access_test/matched')
    if '--whisper-plan' in sys.argv:sys.argv.remove('--whisper-plan')
from kaggle.cli import main
sys.exit(main())


