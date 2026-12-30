import sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path('hf_access_test/audit_deps').resolve()))
os.environ['HF_HUB_OFFLINE']='1'
from faster_whisper import WhisperModel
p=Path('hf_access_test/v5_verify')
model=WhisperModel('hf_access_test/whisper_small',device='cpu',compute_type='int8',cpu_threads=4)
panel=json.loads((p/'panel.json').read_text())
with (p/'second.jsonl').open('w',encoding='utf8') as f:
    for i,d in enumerate(panel):
        segments,_=model.transcribe(str(p/f'{i}.wav'),language='en' if d['language']=='en' else 'hi',beam_size=2,temperature=0,condition_on_previous_text=False)
        hyp=' '.join(s.text.strip() for s in segments)
        print(json.dumps(dict(i=i,id=d['id'],hyp=hyp)),file=f,flush=True)
        if i%10==0:print(i,flush=True)
