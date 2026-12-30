"""Cross-check old WER counts and compute pooled WER and CER per condition."""
from v5_phase1_exposure import rows, reports, out
import csv
from collections import defaultdict, Counter

speed=list(rows(out/'speed.csv'))
previous=list(rows(reports/'v5_noise/paired_300.csv'))
assert len(speed)==len(previous)==300
metrics=defaultdict(Counter)
def add(r, name, w, c):
    key=r['lang'],name
    metrics[key].update(clips=1,words=int(r['words']),chars=int(r['chars']),W=int(w),C=int(c))

for i,(r,old) in enumerate(zip(speed,previous)):
    assert int(r['index'])==i and all(r[k]==v for k,v in old.items()), i
    for method in ['baseline','noise10','fast125','both']:
        add(r,method,r[method],r[method+'_C'])
seen=set()
for r in rows(reports/'v5_noise/demand.csv'):
    ref=speed[int(r['index'])]
    assert all(r[k]==ref[k] for k in ('lang','words','chars'))
    key=r['index'],r['environment'],r['snr']
    assert key not in seen
    seen.add(key)
    if r['environment']=='original':
        assert r['word_errors']==ref['baseline'] and r['char_errors']==ref['baseline_C']
    else:
        add(r,r['environment']+r['snr'],r['word_errors'],r['char_errors'])
assert len(seen)==2100 and len(metrics)==30
with (out/'conditions.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['language','condition','clips','WER','CER'])
    for (lang,name),d in sorted(metrics.items()):
        assert d['clips']==100
        writer.writerow([lang,name,100,round(100*d['W']/d['words'],2),round(100*d['C']/d['chars'],2)])
