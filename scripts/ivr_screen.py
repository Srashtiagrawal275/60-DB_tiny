"""Duration-matched screen. No automatic clearance of negative results."""
import numpy as np
from ivr_metadata import cache,json,Path
from collections import Counter
packed=Path('D:/STT-60db-data/packed')
def env(x,rate):
    n=rate//50
    return np.log(1e-6+np.mean(x[:len(x)//n*n].reshape(-1,n)**2,axis=1))
import sys,ast,re
if '--full' in sys.argv:
    targets=[]
    root=Path('hf_access_test/kaggle_ivr')
    candidates=json.loads((cache/'strict_review.json').read_text())
    assert len(candidates)==200
    targets=[(r['sec'],None) for r in candidates]
else:
    with np.load(cache/'screen_only.npz') as f:
        targets=[(len(f[k])/48000,env(f[k],48000)) for k in f.files]
packs={};seen=set();count=Counter();best=[-1.]*len(targets)
files=[Path('data/manifests/model2_v5_train_manual_filtered.jsonl'),packed/'v4_full_w4.jsonl',packed/'v1_train.jsonl',packed/'v1_val.jsonl']
if '--full' in sys.argv:
    splits=ast.literal_eval(re.search(r'EVAL_SETS = (\[.*?\])',Path('scripts/m2_cleanup_proposal.py').read_text(encoding='utf8'),re.S)[1])
    files.extend(packed/(s+'.jsonl') for s in splits if s!='v1_val')
    files.append(Path('experiments/v5/v5_dev_vaani.jsonl'))
queue=[]
for file in files:
    with file.open(encoding='utf8') as f:
        for line in f:
            if (file.stem=='v1_train' or (file.stem=='v1_val' and '--full' not in sys.argv)) and 'hi_indicvoices:' not in line:continue
            d=json.loads(line)
            loc=d.get('pcm_set') or file.stem
            a,n=d.get('offset',d['id']),d['n']
            if (loc,a,n) in seen:continue
            seen.add((loc,a,n))
            matches=[i for i,(t,_) in enumerate(targets) if abs(t-n/16000)<=.1]
            if not matches:continue
            queue.append((loc,a,n,matches))
audio=np.load('reports/model2_v5_averaged_qualification/dev_audio.npz')
features=[]
for loc,a,n,matches in sorted(queue):
    if loc=='v5_dev_vaani':
        x=audio[a]
    else:
        if loc not in packs:packs[loc]=np.memmap(packed/(loc+'.pcm'),dtype='<i2',mode='r')
        x=packs[loc][a:a+n]
    assert len(x)==n
    features.append((env(x.astype(float)/32768,16000),matches))
print('Prepared',len(features),flush=True)
if '--full' in sys.argv:
    import time
    for i in range(120):
        if len(list(root.glob('*.npz')))==200:break
        time.sleep(5)
    targets=[]
    for r in candidates:
        with np.load(root/(r['shard']+'_'+str(r['row'])+'.npz')) as f:
            assert abs(float(f['seconds'])-r['sec'])<.1 and np.isfinite(f['env']).all()
            targets.append((r['sec'],f['env']))
for y,matches in features:
            count['compared_locations']+=1
            for i in matches:
                z=targets[i][1];k=min(len(y),len(z))
                b=y[:k]-y[:k].mean();c=z[:k]-z[:k].mean()
                denom=np.sqrt((b@b)*(c@c))
                v=(b@c)/denom if denom else np.nan
                if np.isfinite(v):best[i]=max(best[i],float(v))
                else:count['undefined']+=1
                count['comparisons']+=1
report=dict(sample=len(targets),locations=len(seen),counts=count,max_correlations=best)
print(count,max(best),min(best))
Path('reports/phase1/ivr_screen_full.json' if '--full' in sys.argv else 'reports/phase1/ivr_screen.json').write_text(json.dumps(report,indent=2))
