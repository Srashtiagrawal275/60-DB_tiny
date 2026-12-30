import csv
from pathlib import Path
p=Path(__file__).parent
rows=list(csv.DictReader(open(p/'clip_comparison.csv',encoding='utf-8-sig')))
for sign in [-1,1]:
 def counts(r,h):
  a=[(j,0) for j in range(len(h)+1)]
  for i,x in enumerate(r,1):
   b=[(i,0)]
   for j,y in enumerate(h,1):
    z=min(a[j],b[-1])
    b.append(min((z[0]+1,z[1]),(a[j-1][0]+(x!=y),a[j-1][1]+sign*(x!=y))))
   a=b
  return sign*a[-1][1]
 print(sign,[sum(counts(d['ref'].split(),d[k].split()) for d in rows) for k in ['36200','36450']])
for k in ['36200','36450']:
 print(k,sum(len(d[k].split()) for d in rows),sum(not d[k] for d in rows),sum(d[k]==d['ref'] for d in rows))
for cat in ['improved','unchanged','regressed']:
 g=[d for d in rows if d['category']==cat]
 print(cat,sorted(g,key=lambda d:float(d['WER_delta']))[len(g)//2]['id'])
with open(p/'examples.md','w',encoding='utf8') as f:
 for cat in ['improved','unchanged','regressed']:
  g=[d for d in rows if d['category']==cat]
  for label,l in [('Median WER change',[sorted(g,key=lambda d:float(d['WER_delta']))[len(g)//2]]),('Largest absolute word error changes',[d for d in g if abs(int(d['errors_delta']))>=4])]:
   for d in l:
    print('###',cat,label,d['id'],d['errors_delta'],'errors\n\nReference —',d['ref'],'\n\n36,200 —',d['36200'],'\n\n36,450 —',d['36450'],'\n',file=f)
