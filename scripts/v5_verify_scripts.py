import re,csv,json
from collections import defaultdict,Counter
from pathlib import Path
from audit_v5_languages import align
def script(t):
    return ('L' if re.search('[a-zA-Z]',t) else '')+('D' if re.search('[\u0900-\u097f]',t) else '')
stats=defaultdict(Counter)
def add(tag,r,h):
    c=stats[tag];c['n']+=1
    c['script_change']+=int(script(r)!=script(h))
    for op,x,y,_ in align(r.split(),h.split()):
        if op=='S':
            c['S']+=1
            c['cross_script']+=int((script(x),script(y)) in [('L','D'),('D','L')])
p=Path('hf_access_test/v5_verify')
for d,a in zip(json.loads((p/'panel.json').read_text()),map(json.loads,(p/'current.jsonl').read_text().splitlines()),strict=True):
    add('panel_'+d['language']+'_'+d['tag'],d['text_norm'],a['hyp'])
with open('reports/model2_v5_averaged_qualification/paired_scores.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        add('dev_'+(r['lang'] if r['source'].startswith('vaani') else 'extra-en'),r['reference'],r['average'])
with open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):add('stream_'+r['lang'],r['reference'],r['stream_after'])
print(stats)
Path('reports/phase1/script_substitutions.json').write_text(json.dumps(stats,indent=2))
