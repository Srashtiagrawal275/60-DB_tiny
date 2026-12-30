"""Ranking for rate coverage. No predicted text or prior risk scores are read."""
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np

manifest=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
held={r['group'] for r in map(json.loads,open('experiments/v5/v5_dev_vaani.jsonl',encoding='utf8'))}
audio={}
for r in csv.DictReader(open('reports/model2_v5_all_scores.csv',encoding='utf-8-sig')):
    audio[r['clip_id']]=(float(r['rms_dbfs']),float(r['rail_pct']),r['digest'])
pools=defaultdict(list)
counts=Counter()
for r in map(json.loads,manifest.open(encoding='utf8')):
    assert r['group'] not in held
    seconds=r['n']/16000
    lang=r['language']
    bucket='short' if seconds<2 else 'mid' if seconds<=8 else 'long'
    signal=audio.get(r['id'])
    db,rail,digest=signal if signal else (None,None,None)
    flag='unmeasured' if not signal else 'check' if rail>1 or db< -55 else 'ok'
    pools[lang,bucket].append((r['id'],r['source'],r['group'],seconds,len(r['text'].split())/seconds,db,rail,digest,flag))
    counts[r['group']]+=1
with open('reports/rate_rank.csv','w',newline='',encoding='utf8') as f:
    w=csv.writer(f)
    w.writerow('lang,duration_bin,priority,id,source,group,seconds,wps,rms_dbfs,rail_pct,digest,signal,group_clips,rate_percentile'.split(','))
    for (lang,bucket),rows in sorted(pools.items()):
        rates=np.sort([r[4] for r in rows])
        pct=np.searchsorted(rates,[r[4] for r in rows],side='left')/len(rows)
        # Prefer upper quartile, demote extreme rates pending alignment, rotate groups.
        buckets=defaultdict(list)
        for r,p in zip(rows,pct):
            buckets[r[2]].append((r,p))
        ranked=[]
        for group,items in buckets.items():
            for turn,(r,p) in enumerate(sorted(items,key=lambda t:(t[0][-1]!='ok',abs(t[1]-.9),t[0][0]))):
                ranked.append((r[-1]!='ok',turn,abs(p-.9),counts[group],r,p))
        for i,(*_,r,p) in enumerate(sorted(ranked),1):
            w.writerow([lang,bucket,i,*r,counts[r[2]],round(p,5)])
        print(lang,bucket,len(rows),len(buckets),np.round(np.percentile(rates,[50,90]),2),Counter(r[-1] for r in rows))
