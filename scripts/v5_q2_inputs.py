"""Build private, bounded qualification inputs. No full corpus or credentials."""
from pathlib import Path
import json,hashlib,zipfile,random
from scripts.v5_r1_data import ROOT,TRAIN,PD,rows
from src.training.v5_r1 import OLD,INIT
D=ROOT/'kaggle/build_v5/q2'
def build():
    assert hashlib.sha256(TRAIN.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    rng=random.Random(36200)
    pools={l:[] for l in ['hi','hi-en','en']}
    for d in rows(TRAIN):
        if 5.5<=d['n']/16000<=6:pools[d['language']].append(d)
    for v in pools.values():rng.shuffle(v)
    clips=[pools[l][i] for i in range(32) for l in pools]
    assert len({d['id'] for d in clips})==96
    data=D/'data';data.mkdir(parents=True,exist_ok=True)
    meta=[]
    with (D/'qual.pcm').open('wb') as f:
        for d in clips:
            with open(PD/(d['pcm_set']+'.pcm'),'rb') as a:
                a.seek(2*d['offset']);x=a.read(2*d['n']);assert len(x)==2*d['n']
            meta.append(dict(offset=f.tell()//2,**{k:d[k] for k in ('id','language','text','text_orig','text_norm','n')}))
            f.write(x)
    (D/'qual.jsonl').write_text(''.join(json.dumps(d)+'\n' for d in meta))
    with zipfile.ZipFile(data/'q2inputs.bin','w',zipfile.ZIP_STORED) as z:
        for p in [OLD,INIT,D/'qual.pcm',D/'qual.jsonl']:z.write(p,p.name)
    (data/'dataset-metadata.json').write_text(json.dumps(dict(title='stt60db-v5-q2-inputs',id='srashtiagrawal0810/stt60db-v5-q2-inputs',licenses=[{'name':'other'}])))
if __name__=='__main__':build()
