"""Check word counts and summarize paired likelihoods from replay_hain.py."""
from pathlib import Path
import csv,json
from collections import Counter
import numpy as np

root=Path(__file__).resolve().parents[1]
p=root/'reports/v5_hain_replay'
def read(f):
    with f.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
rows=read(p/'pairs.csv')
refs=read(root/'reports/model2_v5_averaged_qualification/paired_scores.csv')
assert len({(r['index'],r['word_index']) for r in rows})==len(rows)
for form,sym in [('hain','\u0939\u0948\u0902'),('hai','\u0939\u0948')]:
    expected={(i,j) for i,r in enumerate(refs) for j,w in enumerate(r['reference'].split()) if w==sym}
    actual={(int(r['index']),int(r['word_index'])) for r in rows if r['target']==form}
    assert expected==actual

def summary(g):
    out=dict(tokens=len(g),clips=len(set(r['index'] for r in g)),greedy=Counter(r['prediction'] for r in g),ctc=Counter(r['ctc_form'] for r in g))
    for k in ['ref_nasal_advantage','greedy_nasal_advantage']:
        a=np.array([float(r[k]) for r in g if r[k]])
        out[k]=dict(n=len(a),favours_hain=int((a>0).sum()),favours_hai=int((a<0).sum()),near_tie=int((abs(a)<.001).sum()),median=float(np.median(a)))
    return out

results={}
for form in ['hain','hai']:
    g=[r for r in rows if r['target']==form]
    for label,col,term in [('all',None,None),('hindi','lang','hi'),('hinglish','lang','hi-en'),('last','position','last'),('internal','position','internal'),('decoded_hai','prediction','hai')]:
        results[form+'_'+label]=summary([r for r in g if not col or r[col]==term])
    results[form+'_changed_replay_clips']=len({r['index'] for r in g if r['replay_equal']=='0'})
for folder in ['v5_hain_panel','v5_hain_checked','v5_hain']:
    file=root/'reports'/folder/'pairs.csv'
    if not file.exists():continue
    alt=read(file)
    altmap={(r['index'],r['word_index']):r for r in alt}
    matched=[(r,altmap[(r['index'],r['word_index'])]) for r in rows if (r['index'],r['word_index']) in altmap]
    results[folder]=dict(clips=len(set(a['index'] for a,b in matched)),tokens=len(matched),
      changed_words=sum(a['prediction']!=b['prediction'] for a,b in matched),
      changed_transcripts=len({b['index'] for a,b in matched if not int(b['replay_equal'])}),
      changed_preference=sum((float(a['ref_nasal_advantage'])>0)!=(float(b['ref_nasal_advantage'])>0) for a,b in matched))
(p/'summary.json').write_text(json.dumps(results,indent=2))
for k,v in results.items():
    if k.startswith('v5_') or 'all' in k or k=='hain_decoded_hai':print(k,v)
