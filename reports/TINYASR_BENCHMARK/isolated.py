"""Sequential wall/CPU timing repeat with no concurrent accuracy workers."""
from pathlib import Path
import sys,os,json,subprocess
from score import rows,D
out=D/'isolated';out.mkdir(exist_ok=True)
s=rows('panel')
chosen=[]
for j in range(4):
    for l in ('en','hi','hi-en'):
        for fast in (False,True):
            a=[r for r in s if r['condition']=='original' and r['lang']==l and (r['wps']>=3.5)==fast]
            chosen.append(a[j])
with (out/'panel.jsonl').open('x') as f, (out/'audio.f32').open('xb') as b,(D/'audio.f32').open('rb') as src:
    for r in chosen:
        src.seek(r['offset']);r['offset']=b.tell();b.write(src.read(4*r['n']));print(json.dumps(r),file=f)
env=dict(os.environ,E08_ISO='isolated')
for mode in ['greedy','beam','live','file','file1']:
    if mode in ['greedy','beam']:subprocess.run([sys.executable,str(D/'v5.py'),mode],env=env,check=True)
    else:
        for lang in ['en','hi']:subprocess.run(['node',str(D/'tiny.cjs'),sys.argv[1],lang,mode],env=env,check=True)

