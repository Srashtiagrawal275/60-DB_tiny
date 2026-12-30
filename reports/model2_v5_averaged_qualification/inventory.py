import csv,json,hashlib,numpy as np,collections
from pathlib import Path
from scripts.m2_cleanup_proposal import EVAL_SETS,PD
p=Path(__file__).parent;root=Path('experiments/v5')
def rows(f):
 with open(f,encoding='utf8') as fp:
  for l in fp:yield json.loads(l)
def load(f):return list(rows(root/f))
dev=load('v5_dev_vaani.jsonl');cv=load('cv28_india/v5_cv28_add.jsonl')
groups=set();ids=set();texts=set();prior={}
for fn in [PD/(n+'.jsonl') for n in EVAL_SETS+['v4_full_w4','v4_full','v3_gate_train','v2_gate_train','v1_train','v1_cv27_hi_probe','trial_val']]+[Path('data/manifests/model2_v5_train_manual_filtered.jsonl')]:
 if not fn.exists():continue
 hits=collections.Counter()
 dg=set(d['group'] for d in dev);di=set(d['id'] for d in dev)
 for d in rows(fn):
  key=d['id'].split(':',1)[-1];ids.add(key);groups.add(d.get('group'));texts.add(d.get('text'))
  hits['speaker']+=d.get('group') in dg;hits['id']+=d['id'] in di
 prior[fn.stem]=dict(hits)
print('prior hits',[(k,v) for k,v in prior.items() if sum(v.values())])
a=np.load(p/'dev_audio.npz')
def digest(x):return hashlib.blake2b(x.tobytes(),digest_size=16).hexdigest()
trainhash={m['digest'] for m in rows('reports/v5_audio.jsonl')}
h={d['id']:digest(a[d['id']]) for d in dev}
print('vaani unique, pcm overlap',len(set(h.values())),len(set(h.values())&trainhash))
eligible=lambda d:d['group'] and d['group'] not in groups and d['id'].split(':',1)[-1] not in ids and d['text'] not in texts
print('vaani match',sum(eligible(m) for m in dev))
from collections import Counter
votes={r['path']:r for r in csv.DictReader(open(root/'cv28_india/wanted.tsv',encoding='utf8'),delimiter='\t')}
raw=Path('D:/STT-60db-data/raw/en_cv28_india_v5/flac16k')
import soundfile as sf
ok=[];seen=set(h.values())
for d in cv:
 if not eligible(d):continue
 k=d['id'].split(':')[1];v=votes[k]
 if int(v['up_votes'])<2 or int(v['down_votes']) or d['raw_text']!=v['sentence']:continue
 x,s=sf.read(raw/(k[:-4]+'.flac'),dtype='int16')
 assert s==16000 and hashlib.sha256(x.tobytes()).hexdigest()==d['sha256']
 if digest(x) in seen|trainhash:continue
 seen.add(digest(x));ok.append(d)
print('CV28',len(ok),sum(d['n'] for d in ok)/57600000,len(set(d['group'] for d in ok)))
print('dev data',[(l,len(g),len(set(d['group'] for d in g)),len(set(d['state'] for d in g))) for l in ['hi','hi-en','en'] for g in [[d for d in dev if d['language']==l]]])
with (p/'overlap.json').open('x') as fp:json.dump(dict(prior=prior,dev_n=len(dev),dev_unique_pcm=len(set(h.values())),dev_pcm_matches=len(set(h.values())&trainhash),dev_clean_ids=[m['id'] for m in dev if eligible(m) and h[m['id']] not in trainhash],cv28_clean_ids=[d['id'] for d in ok]),fp,indent=2)
