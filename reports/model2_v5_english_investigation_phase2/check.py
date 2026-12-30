from pathlib import Path
from src.evaluation.metrics import edit_distance
import re,json,hashlib,pandas as pd
p=Path(__file__).parent
for f in re.findall(r'\]\(([^)]+)\)',(p/'report.md').read_text(encoding='utf-8-sig')):assert (p/f).is_file(),f
for f,h in json.load(open(p.parent/'model2_v5_english_investigation/audit.json')).items():
 if not f.isdigit():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
d=pd.read_csv(p/'paired.csv');r=pd.read_csv(p/'replay.csv')
assert len(r)==r.id.nunique()==r.digest.nunique()==12000 and len(d)==400
assert not set(d.id)&set(r.id)
for u in ['36200','36450']:
 t=json.load(open(p/f'trace{u}.json'))
 for i,row in d.iterrows():
  events=t[row.id]['events']
  assert sum(k!=0 for _,k in events)==row['tokens'+u]
  assert row['word'+'s']>0 and row['errors'+u]==sum(row[k+u] for k in 'SDI')
  assert edit_distance(row.ref,row[u])==sum(row['token_'+k+u] for k in 'SDI')
 print(u,sum(d[u].str.strip()!=d[u]),sum(d['token_'+k+u].sum() for k in 'SDI'),d['C'+u].sum())
print('passed')

