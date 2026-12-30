import json,csv,hashlib
from pathlib import Path
p=Path(__file__).parent
z=list(csv.DictReader(open(p/'paired_scores.csv',encoding='utf8')))
ids={r['id'].split(':',1)[-1] for r in z};groups={r['speaker'] for r in z}
prior=json.load(open(p/'overlap.json'))['prior']
audit={}
for path in Path('D:/STT-60db-data/packed').glob('*.jsonl'):
 if path.stem in prior or 'synth' in path.stem:continue
 a=b=0
 for line in open(path,encoding='utf8'):
  v=json.loads(line)
  a+=v.get('group') in groups
  b+=str(v.get('id')).split(':',1)[-1] in ids
 audit[path.stem]=[a,b]
print('other indexes',len(audit),{k:v for k,v in audit.items() if sum(v)})
with open(p/'other_indexes.json','x') as f:json.dump(audit,f,indent=2)
for lang in ['hi','hi-en','en']:
 g=[r for r in z if r['lang']==lang]
 print(lang,len(g),sum(float(r['seconds']) for r in g)/3600)
 for s in [True,False]:
  h=[r for r in g if (float(r['seconds'])<4)==s]
  print(s,len(h),[round(100*sum(int(r[k+'_edits']) for r in h)/sum(int(r[k+'_words']) for r in h),3) for k in ['baseline','average']])
