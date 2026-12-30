import json,re,collections,csv
from pathlib import Path
train={r['id']:(r['language'],r['text_norm']) for r in map(json.loads,open('data/manifests/model2_v5_train_manual_filtered.jsonl',encoding='utf8'))}
out={}
for r in map(json.loads,open('experiments/v5/data_audit/rows.jsonl',encoding='utf8')):
 if r['id'] not in train or not r.get('label_issue'):continue
 l,t=train[r['id']]
 c=out.setdefault(r['label_issue'],collections.Counter());c[l]+=1
out['final_hain']={}
for r in csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')):
 c=out['final_hain'].setdefault(r['lang'],collections.Counter())
 if r['reference'].split()[-1]=='हैं':
  c['references']+=1
  c['decoded_hai']+=int(r['stream_after'].split()[-1:]==['है'])
  c['exact']+=int(r['stream_after'].split()[-1:]==['हैं'])
out['scripts']={}
for l,t in train.values():
 s=('L' if re.search('[a-zA-Z]',t) else '')+('D' if re.search('[\u0900-\u097f]',t) else '')
 out['scripts'].setdefault(l,collections.Counter())[s]+=1
print(out)
Path('reports/phase1/final_forms.json').write_text(json.dumps(out,indent=2))
