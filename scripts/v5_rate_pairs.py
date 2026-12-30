"""Matched natural-rate comparison, a private index only. Preserve the pilot."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json
root=Path('hf_access_test/finetune_v1')
def read(p):
    with Path(p).open(encoding='utf8') as f:yield from map(json.loads,f)
pilot=list(read(root/'pilot.jsonl'))
blocked={r['id'] for r in pilot}
blocked.update(d['id'] for d in read('reports/model2_v5_pilot250/pilot.jsonl'))
blocked.update(d['id'] for d in json.loads(Path('hf_access_test/v5_verify/panel.json').read_text()))
texts={d['text_norm'] for d in pilot};groups=Counter(d['group'] for d in pilot)
def speed(d):return len(d['text_norm'].split())*16000/d['n']
def key(d):
    last=d['text_norm'].split()[-1]
    return d['language'],d['source'],last if last in ('है','हैं') else '-',d['n']//8000
pool=defaultdict(list)
for d in read(root/'full.jsonl'):
    if d['id'] not in blocked and speed(d)>=3.5 and 32000<=d['n']<=240000 and 'indicvoices' not in d['source']:
        pool[key(d)].append(d)
options=[]
for i,d in enumerate(pilot):
    if 1.5<=speed(d)<=2.8:
        for alt in pool[key(d)]:
            if alt['group']!=d['group'] and abs(alt['n']-d['n'])<=4000:
                options.append((abs(alt['n']-d['n']),i,alt['id'],alt))
used=set();swaps=[];counts=Counter()
for gap,i,_,alt in sorted(options,key=lambda a:a[:3]):
    l=alt['language']
    if counts[l]>=120 or i in used or alt['text_norm'] in texts or groups[alt['group']]>=10:continue
    d=pilot[i];used.add(i);texts.add(alt['text_norm']);groups[alt['group']]+=1
    counts[l]+=1
    swaps.append(dict(index=i,original=d['id'],replacement=alt,old_wps=speed(d),new_wps=speed(alt),duration_delta=gap/16000))
assert len(swaps)==360 and max(groups.values())<=10
file=root/'rate_pairs.jsonl'
with file.open('w',encoding='utf8') as f:
    for d in swaps:print(json.dumps(d),file=f)
summary=dict(pairs=counts,source=Counter(d['replacement']['source'] for d in swaps),max_duration_delta=max(d['duration_delta'] for d in swaps),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
print(summary)
Path('reports/phase1/rate_pairs.json').write_text(json.dumps(summary,indent=2))

