from v5_candidate_eval import *
import random
from pathlib import Path
ids={json.loads(line)['id'] for line in open('reports/model2_v5_pilot250/pilot.jsonl',encoding='utf8')}
pool=defaultdict(list)
for line in open('hf_access_test/finetune_v1/full.jsonl',encoding='utf8'):
 r=json.loads(line)
 if r['id'] in ids and r['source'].startswith('vaani'):pool[r['language']].append(r)
rng=random.Random(2312)
rows=[];audio={}
for l in ['en','hi-en','hi']:
 print(l,len(pool[l]),flush=True)
 for r in rng.sample(pool[l],min(len(pool[l]),150)):
  rows.append(dict(id=r['id'],lang=l,seconds=r['n']/16000,reference=r['text_norm']))
  audio[r['id']]=np.memmap(r['pcm_set']+'.pcm',mode='r',dtype='<i2',offset=r['offset']*2,shape=(r['n'],))
with torch.inference_mode():
 m,tok=model_for('36450')
 print('parameters',sum(t.numel() for t in m.parameters()),flush=True)
 d=defaultdict(Counter)
 for i,r,enc,ids in batches(rows,audio,m,LogMel().cuda()):
  a=r['reference'].strip();b=tok.decode(ids).strip()
  d[r['lang']].update(n=1,w=len(a.split()),c=len(a),we=edit_distance(a.split(),b.split()),ce=edit_distance(a,b))
 for l,v in d.items():
  v['WER']=round(100*v['we']/v['w'],2);v['CER']=round(100*v['ce']/v['c'],2)
 print(d)
 (out/'pilot_seen_36450.json').write_text(json.dumps(d,indent=2))
