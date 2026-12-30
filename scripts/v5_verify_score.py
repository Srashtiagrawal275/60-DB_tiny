"""Paired diagnostics, independent model disagreement is not a human verdict."""
import json,html,re,unicodedata
from audit_v5_languages import align
from pathlib import Path
from collections import Counter,defaultdict
p=Path('hf_access_test/v5_verify')
panel=json.loads((p/'panel.json').read_text())
def read(name):
    return [json.loads(l) for l in (p/name).read_text().splitlines()]
current=read('current.jsonl');second=read('second.jsonl')
assert len(current)==len(panel)==len(second)==72
def clean(t):
    return ' '.join(re.sub(r'[^a-z0-9\u0900-\u0963\u0966-\u097f]+',' ',unicodedata.normalize('NFC',t.lower())).split())
def distance(a,b):
    return sum(op!='M' for op,*_ in align(a,b))
groups=defaultdict(Counter)
body=['<!doctype html><meta charset="utf-8"><title>Local V5 listening review</title><style>body{font:18px system-ui;max-width:780px;margin:auto}article{border-bottom:1px solid #ccc;padding:20px}summary{cursor:pointer}</style><h1>V5 listening review</h1><p>Listen and write the exact speech before revealing any labels. Mark partial endings, competing voices, ambiguity and script variants separately.</p>']
for i,(d,a,b) in enumerate(zip(panel,current,second)):
    assert d['id']==a['id']==b['id']
    l=d['language'];g=groups[l+'_'+d['tag']]
    r,x,y=map(clean,[d['text_norm'],a['hyp'],b['hyp']])
    w=distance(r,x);q=distance(r,y);m=distance(x,y)
    g.update(n=1,chars=len(r),v5=w,second=q,both_high=int(min(q,w)>=.5*len(r)),second_close=int(q<=.2*len(r)),agree_against=int(m<=.25*max(len(x),len(y),1) and x and y and min(w,q)>=.5*len(r) or 0))
    body.append(f'<article>Clip {i+1} <audio controls preload="none" src="{i}.wav"></audio><details><summary>Reveal</summary>')
    for key,t in [('Training',d['text_norm']),('V5',a['hyp']),('Whisper',b['hyp'])]:
        body.append('<p>'+key+' · '+html.escape(t)+'</p>')
    body.append('</details></article>')
for k,g in groups.items():
    for name in ['v5','second']:g[name+'_cer']=round(100*g[name]/g['chars'],2)
print(dict(groups))
(p/'listen.html').write_text(''.join(body),encoding='utf8')
Path('reports/phase1/paired_recognition.json').write_text(json.dumps(groups,indent=2))
