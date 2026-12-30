"""Paired, speaker-group bootstrap of WER changes in percentage points."""
from pathlib import Path
import csv,json
import numpy as np

reports=Path(__file__).resolve().parents[1]/'reports'
def read(name):
    with (reports/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

rows=read('v5_noise/paired_300.csv')
refs=read('model2_v5_streaming_parity/final_comparison.csv')
assert len(rows)==len(refs)==300
assert all(i==int(r['index']) and r['lang']==refs[i]['lang'] and int(r['baseline'])==int(refs[i]['offline_words']) for i,r in enumerate(rows))
rng=np.random.default_rng(527)
result={}
for lang in ('all','en','hi','hi-en'):
    indices=[i for i,r in enumerate(rows) if lang in ('all',r['lang'])]
    groups=sorted({refs[i]['group'] for i in indices})
    cols=['words','baseline','noise10','fast125','both']
    table=np.array([[int(rows[i][k]) for k in cols] for i in indices])
    bygroup=np.zeros((len(groups),len(cols)),dtype=int)
    np.add.at(bygroup,[groups.index(refs[i]['group']) for i in indices],table)
    totals=table.sum(axis=0)
    samples=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000)@bygroup
    stats={'clips':len(indices),'groups':len(groups),'words':int(totals[0])}
    for j,key in enumerate(cols[1:],1):
        delta=100*(samples[:,j]-samples[:,1])/samples[:,0]
        stats[key]=dict(errors=int(totals[j]),wer=round(100*totals[j]/totals[0],2),
                        change95=np.percentile(delta,[2.5,97.5]).round(2).tolist(),
                        worse=int((table[:,j]>table[:,1]).sum()))
    result[lang]=stats
print(json.dumps(result))
(reports/'v5_noise/summary_300.json').write_text(json.dumps(result,indent=2))
