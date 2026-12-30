"""Validate aggregate Kaggle results and check within-candidate similarity."""
import numpy as np
from itertools import combinations
from collections import Counter
from ivr_metadata import cache,json,Path
rows=json.loads((cache/'strict_review.json').read_text())
files=Path('hf_access_test/kaggle_ivr')
audio=[]
channels=Counter()
peaks=[]
for r in rows:
    with np.load(files/(r['shard']+'_'+str(r['row'])+'.npz')) as z:
        assert abs(float(z['seconds'])-r['sec'])<.1
        channels[int(z['channels'])]+=1
        peaks.append(float(z['peak']))
        audio.append(z['env'])
assert len(audio)==200
scores=[]
for x,y in combinations(audio,2):
    if abs(len(x)-len(y))<=5:
        n=min(len(x),len(y))
        scores.append(float(np.corrcoef(x[:n],y[:n])[0,1]))
assert np.isfinite(scores).all()
res=dict(channels=channels,peak_over_one=sum(p>1 for p in peaks),max_peak=max(peaks),pairs=len(scores),max_correlation=max(scores))
print(res)
Path('reports/phase1/ivr_internal.json').write_text(json.dumps(res,indent=2))
external=json.loads(Path('reports/phase1/ivr_screen_full.json').read_text())
assert len(external['max_correlations'])==len(rows)
flags={i for i,v in enumerate(external['max_correlations']) if v>=.7}
for i,j in combinations(range(len(audio)),2):
    x,y=audio[i],audio[j]
    n=min(len(x),len(y))
    if abs(len(x)-len(y))<=5 and np.corrcoef(x[:n],y[:n])[0,1]>=.7:
        flags.update([i,j])
(cache/'listening_priority.json').write_text(json.dumps([dict(shard=rows[i]['shard'],row=rows[i]['row'],score=external['max_correlations'][i]) for i in sorted(flags)]))
print(len(flags))
