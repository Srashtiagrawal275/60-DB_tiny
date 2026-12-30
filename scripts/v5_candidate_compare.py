"""Paired development comparison with 95% intervals resampling speaker groups."""
import json,csv,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
out=Path('reports/phase1')
rows=list(csv.DictReader(open('reports/model2_v5_averaged_qualification/paired_scores.csv',encoding='utf-8-sig')))
stage=sys.argv[1] if len(sys.argv)>1 else 'avg'
matched = {f'{arm}{n}' for arm in ('clean','noise') for n in range(36460,36501,10)}
assert stage in matched or stage in ('avg','50','100','150','36450')
def scores(name):
    rr=json.loads((out/f'candidate_{name}_rows.json').read_text())
    d={r['index']:r for r in rr}
    assert len(rr)==len(d)==len(rows) and sorted(d)==list(range(len(rows)))
    return d
def compare(a,b):
    rng=np.random.default_rng(36200)
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(6)))
    for i,r in enumerate(rows):
        x=a[i];y=b[i]
        assert r['speaker'] and (x['lang'],x['words'],x['chars'])==(y['lang'],y['words'],y['chars'])
        groups[x['lang']][r['speaker']]+=np.array([x['words'],x['chars'],y['edits']-x['edits'],y['char_edits']-x['char_edits'],y['final_match']-x['final_match'],1])
    result={}
    for lang,g in groups.items():
        samples=np.array(list(g.values()))
        n=len(samples)
        draws=rng.multinomial(n,np.full(n,1/n),size=5000)@samples
        result[lang]={'groups':n}
        for name,k,den in [('WER',2,0),('CER',3,1),('final_accuracy',4,5)]:
            result[lang][name]=np.round([100*samples[:,k].sum()/samples[:,den].sum(),*np.percentile(100*draws[:,k]/draws[:,den],[2.5,97.5])],3).tolist()
    return result
res={s:compare(scores(s),scores(stage)) for s in (['36450','avg']+(['clean'+stage[-5:]] if stage.startswith('noise') else []) if stage in matched else ['base','avg']) if s!=stage}
(out/f'paired_delta_{stage}.json').write_text(json.dumps(res,indent=2))
print(res)
