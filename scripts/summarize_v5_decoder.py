"""Paired speaker-group bootstrap. Re-run after v5_decoder_audit.py finishes."""
from pathlib import Path
import csv
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parents[1]/'reports'
p=root/'v5_decoder_audit'
def read(name):
    with name.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
ref=read(root/'model2_v5_streaming_parity/final_comparison.csv')
rows=read(p/'panel.csv')
methods=list(dict.fromkeys(r['method'] for r in rows))
assert len(rows)==2100 and len(methods)==7
d={(int(r['index']),r['method']):r for r in rows}
assert len(d)==2100
for i,r in enumerate(ref):
    h=d[i,'greedy']
    assert h['baseline_match']=='1' and int(h['edits'])==int(r['offline_words']) and int(h['char_edits'])==int(r['offline_chars'])
results=[]
rng=np.random.default_rng(42)
for lang in ['all','en','hi-en','hi']:
    ids=[i for i,r in enumerate(ref) if lang=='all' or r['lang']==lang]
    groups=sorted({ref[i]['group'] for i in ids})
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=5000)
    for method in methods:
        vals=[d[i,method] for i in ids]
        def total(field):return sum(int(v[field]) for v in vals)
        changes=np.array([int(d[i,method]['edits'])-int(d[i,'greedy']['edits']) for i in ids])
        by=np.zeros((len(groups),2))
        for i,delta in zip(ids,changes):
            by[groups.index(ref[i]['group'])]+=[delta,int(d[i,method]['words'])]
        draws=weights@by
        lo,hi=np.percentile(100*draws[:,0]/draws[:,1],[2.5,97.5])
        results.append(dict(lang=lang,method=method,WER=round(100*total('edits')/total('words'),2),CER=round(100*total('char_edits')/total('chars'),2),
            word_delta=int(changes.sum()),lo=round(lo,2),hi=round(hi,2),better=int((changes<0).sum()),worse=int((changes>0).sum()),
            changed=total('changed'),hain=total('hain'),correct_hain=total('correct_hain'),false_hain=total('false_hain'),hai=total('hai'),correct_hai=total('correct_hai')))
with (p/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
for key in ['greedy_ms','beam_ms','rank_ms']:
    x=[float(r[key]) for r in rows if r['method']=='greedy']
    print(key,np.percentile(x,[50,95]),sum(x))
