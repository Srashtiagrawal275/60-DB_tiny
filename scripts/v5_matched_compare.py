"""Paired by speaker. Report all languages and conditions without selecting the best slice."""
import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
p=Path('reports/phase1')
items=list(csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')))
def get(name):
    rows=json.loads((p/f'stress_{name}_rows.json').read_text())
    dd={(d['condition'],d['i']):d for d in rows}
    assert len(dd)==len(rows)==1500
    return dd
def compare(baseline,trial):
    a,b=get(baseline),get(trial)
    assert set(a)==set(b)
    g=defaultdict(lambda:defaultdict(lambda:np.zeros(6)))
    for (cond,i),r in a.items():
        s=b[cond,i];meta=items[i]
        assert r['lang']==meta['lang']==s['lang'] and r['words']==s['words'] and r['chars']==s['chars']
        g[cond+'_'+r['lang']][meta['group']]+=np.array([r['words'],r['chars'],s['edits']-r['edits'],s['char_edits']-r['char_edits'],s['final']-r['final'],1])
    rng=np.random.default_rng(36450)
    out={}
    for name in sorted(g):
        table=np.array(list(g[name].values()))
        n=len(table)
        draws=rng.multinomial(n,[1/n]*n,5000)@table
        out[name]={'groups':n}
        for metric,num,den in [('WER',2,0),('CER',3,1),('last_word_accuracy',4,5)]:
            out[name][metric]=np.round([table[:,num].sum()*100/table[:,den].sum(),*np.percentile(100*draws[:,num]/draws[:,den],[2.5,97.5])],3).tolist()
    return out
if __name__=='__main__':
    results={}
    for baseline,trial in [('avg','36450'),('36450','clean36500'),('36450','noise36500'),('avg','clean36500'),('avg','noise36500'),('clean36500','noise36500')]:
        if (p/f'stress_{trial}_rows.json').exists() and (p/f'stress_{baseline}_rows.json').exists():
            results[trial+'_minus_'+baseline]=compare(baseline,trial)
    print(list(results))
    (p/'matched_stress_deltas.json').write_text(json.dumps(results,indent=2))
