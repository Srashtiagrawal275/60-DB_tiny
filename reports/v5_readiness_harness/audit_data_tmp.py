from scripts.m2_cleanup_proposal import *
import csv
from src.text.tokenizer import Tokenizer
tok=Tokenizer.load(Path('tokenizers/cp_test4_v1.json'))
e=[set() for _ in range(4)]
def fields(d):return d['id'],d['group'],d['text'],text_norm(d['text'])
for p in [PD/(n+'.jsonl') for n in EVAL_SETS]+[ROOT/'experiments/v5/v5_dev_vaani.jsonl']:
 for line in open(p,encoding='utf8'):
  for a,b in zip(e,fields(json.loads(line))):a.add(b)
ex={r['clip_id'] for r in csv.DictReader(open('data/manifests/model2_v5_manual_exclusions.csv',encoding='utf-8-sig'))}
c=Counter();seen=set();n=0;old=0
with open('data/manifests/model2_v5_train_manual_filtered.jsonl','rb') as g:
 for line in open(OUT/'candidate_train_manifest.jsonl','rb'):
  d=json.loads(line);old+=d['n'];assert d['id'] not in seen;seen.add(d['id'])
  if d['id'] in ex:continue
  assert g.readline()==line
  n+=d['n'];c[d['language']]+=1
  for i,(a,b) in enumerate(zip(e,fields(d))):c['match'+str(i)]+=b in a
  c['norm_error']+=text_norm(d['text_orig'])!=d['text_norm'];c['diff']+=d['text']!=d['text_norm'];c['long']+=d['n']>320000
  T=(((d['n']-400)//160+1-7)//2+1)//2
  for k in ['text','text_norm']:
   u=tok.encode(d[k]);c[k+'unk']+=1 in u;c[k+'drop']+=not 0<len(u)<=T;c[k+'repeat']+=len(u)<=T<len(u)+sum(x==y for x,y in zip(u,u[1:]))
 assert not g.read(1) and len(ex)==5 and ex<=seen
print(len(seen),old/57600000,n/57600000,c)
