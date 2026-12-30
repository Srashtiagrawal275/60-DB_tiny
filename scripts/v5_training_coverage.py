import csv,json,collections as c,hashlib
from pathlib import Path
p=Path('reports/phase1')
m=Path('hf_access_test/finetune_v1/full.jsonl')
assert hashlib.sha256(m.read_bytes()).hexdigest()=='039291019807ad50e18a68ff9cabd00758e6f63a40c96c23634a252a433144d9'
bad={r['id']:r['old_reason'] for r in csv.DictReader((p/'v5_r1_ctc.csv').open())}
iv={r['id']:r['scenario'] for r in map(json.loads,open('data/manifests/hi_indicvoices.jsonl',encoding='utf8'))}
out={}
groups=c.defaultdict(c.Counter)
fields=set()
meta=c.defaultdict(lambda:c.defaultdict(c.Counter))
for line in m.open(encoding='utf8'):
 r=json.loads(line);fields.update(r)
 l=r['language']
 for a in ['district','state','l1','sr_in','source','review']:
  if r.get(a):meta[l][a][str(r[a])]+=1
 if r['source']=='hi_indicvoices':meta[l]['scenario'][iv[r['id']]]+=r['n']
 group=r['group'].split(':')[0]
 for k in (l,r['source'],l+'/'+r['source'],l+'/group/'+group):
  d=out.setdefault(k,c.Counter());n=r['n'];g=r['group']
  groups[k][g]+=n
  d['clips']+=1;d['samples']+=n
  if bad[r['id']]=='feasible':
   d['fit']+=1;d['fit_samples']+=n
  if len(r['text'].split())*16000>=3.5*n:
   d['fast']+=1;d['fast_samples']+=n
  if r.get('sr_in')==8000:d['8k']+=1
for k,d in out.items():
 for a in list(d):
  if 'samples' in a:d[a.replace('samples','hours')]=round(d.pop(a)/57600000,3)
 g=groups[k];d['groups']=len(g);d['top10_pct']=round(100*sum(v for _,v in g.most_common(10))/sum(g.values()),2)
 if k in meta:print(k,d)
 if '/group/' in k:print(k,len(g),d['hours'])
for l,ms in meta.items():
 out[l]['metadata']={a:[len(v),sum(v.values())] for a,v in ms.items() if a!="scenario"}
 out[l]['scenario_hours']={a:round(v/57600000,3) for a,v in ms['scenario'].items()}
 print(l,out[l]['metadata'],out[l]['scenario_hours'])
(p/'screened_coverage.json').write_text(json.dumps(out,indent=2))


