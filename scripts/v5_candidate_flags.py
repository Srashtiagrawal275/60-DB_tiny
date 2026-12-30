from collections import Counter,defaultdict
from pathlib import Path
import json
root=Path('hf_access_test/finetune_v1')
def read(p):
    with open(p,encoding='utf8') as f:yield from map(json.loads,f)
meta={d['id']:d for d in read('experiments/v5/data_audit/rows.jsonl')}
summary={}
for name in ['pilot','full','review']:
    c=defaultdict(Counter)
    for d in read(root/(name+'.jsonl')):
        a=meta[d['id']]
        c[d['language']].update(rows=1,rail_above_1pct=int(a['clip']>.01),rail_above_5pct=int(a['clip']>.05),low_estimated_snr=int(a['snr']<15),high_energy_end=int(a['end_cut']),low_activity=int(a['act']<.2))
    summary[name]=c
print(summary['pilot']);print(summary['full'])
Path('reports/phase1/candidate_audio_flags.json').write_text(json.dumps(summary,indent=2))
