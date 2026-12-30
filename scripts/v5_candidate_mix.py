"""Archived CPU decoder measurements, and candidate split diagnostics."""
import csv,json,statistics
from pathlib import Path
from collections import Counter,defaultdict
p=Path('reports/phase1')
d=Path('hf_access_test/finetune_v1')
def read(name):
    with (d/(name+'.jsonl')).open(encoding='utf8') as f:yield from map(json.loads,f)
panel=list(csv.DictReader(open('reports/v5_decoder_audit/panel.csv')))
result={}
for lang in ['en','hi-en','hi']:
    rr=[r for r in panel if r['lang']==lang and r['method']=='greedy']
    assert len(rr)==100
    result[lang]={}
    for method,cols in [('greedy',['greedy_ms']),('beam4',['beam_ms']),('ctc20',['beam_ms','rank_ms'])]:
        costs=[sum(float(r[k]) for k in cols) for r in rr]
        changes=[int(t['edits'])-int(b['edits']) for t,b in zip([r for r in panel if r['lang']==lang and r['method']==method],rr,strict=True) if t['index']==b['index']]
        assert len(changes)==100
        result[lang][method]=dict(median_ms=round(statistics.median(costs),1),p95_ms=round(sorted(costs)[94],1),better=sum(x<0 for x in changes),worse=sum(x>0 for x in changes))
print(result)
pilot=list(read('pilot'))
for mode in ['full','review','pilot']:
    counts=defaultdict(Counter)
    for r in read(mode):
        l=r['language'];a=r['n']/16000;t=r['text_norm'].split()
        counts[l].update(n=1,words=len(t),seconds=a,hain_final=int(t[-1]=='हैं'),hai_final=int(t[-1]=='है'),fast=int(len(t)/a>=3.5),slow=int(len(t)/a<2),prior_indicvoices=int(r['source']=='hi_indicvoices'))
    result[mode]=counts
    print(mode,[(k,c['n'],c['fast'],c['slow'],c['prior_indicvoices']) for k,c in counts.items()])
held=set(r['id'] for r in read('review'))
assert not held.intersection(d['id'] for d in pilot)
assert not held.intersection(r['id'] for r in read('full'))
(p/'decoder_and_mix.json').write_text(json.dumps(result,indent=2))
