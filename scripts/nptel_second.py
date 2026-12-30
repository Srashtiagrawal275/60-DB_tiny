import sys,json,os,random
from pathlib import Path
sys.path.insert(0,str(Path('hf_access_test/audit_deps').resolve()))
os.environ['HF_HUB_OFFLINE']='1'
from faster_whisper import WhisperModel
import numpy as np
p=Path('hf_access_test/nptel_check');p.mkdir(exist_ok=True)
def rows(name):
 with open(name,encoding='utf8') as f:yield from map(json.loads,f)
pool={d['id']:d for d in rows('hf_access_test/finetune_v1/full.jsonl') if d['source']=='en_nptel'}
human=[d['id'] for d in json.loads(Path('hf_access_test/review12_holds.json').read_text()) if d['source']=='en_nptel']
panel=human+random.Random(221264).sample(sorted(set(pool)-set(human)),200)
model=WhisperModel('hf_access_test/whisper_small',device='cpu',compute_type='int8',cpu_threads=4)
with (p/'second.jsonl').open('w',encoding='utf8') as f:
 for i,k in enumerate(panel):
  r=pool[k]
  x=np.memmap(r['pcm_set']+'.pcm',dtype='<i2',mode='r',offset=2*r['offset'],shape=(r['n'],)).astype('float32')/32768
  seg,_=model.transcribe(x,language='en',beam_size=2,temperature=0,condition_on_previous_text=False)
  hyp=' '.join(s.text.strip() for s in seg)
  print(json.dumps(dict(id=k,human=i<3,hyp=hyp,ref=r['text_norm'])),file=f,flush=True)
  if i<3 or i%50==0:print(i,hyp[:90],flush=True)
