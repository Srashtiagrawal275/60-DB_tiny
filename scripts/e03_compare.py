"""Summarize paired E03 comparisons, clustering repeated recordings by speaker label."""
import csv,json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
p=Path('reports/E03')
read=lambda name:json.loads((p/(name+'.json')).read_text(encoding='utf8'))
test=json.load(open('reports/E01/panel.json'))['test']
meta=list(csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')))
cross=list(map(json.loads,(p/'cross_source.jsonl').open(encoding='utf8')))
def ci(groups):
    z=np.array(list(groups.values()))
    n=len(z)
    counts=np.random.default_rng(731).multinomial(n,np.full(n,1/n),size=5000)
    a=counts@z
    return np.round([100*z[:,0].sum()/z[:,1].sum(),*np.percentile(100*a[:,0]/a[:,1],[2.5,97.5])],3).tolist()
r=read('context')
base={x['i']:sum(x[k] for k in 'SDI') for x in r if (x['chunk'],x['left'])==(16,128)}
result={}
for chunk,left in [(16,256),(32,128),(8,128)]:
    groups=defaultdict(lambda:np.zeros(2))
    for x in r:
        if (x['chunk'],x['left'])==(chunk,left):
            groups[meta[x['i']]['group']]+=[sum(x[k] for k in 'SDI')-base[x['i']],x['words']]
    result[f'ctx_{chunk}_{left}']=ci(groups)
panel=list(csv.DictReader(open('reports/v5_decoder_audit/panel.csv')))
for name in ['greedy','beam4','rescore','ctc20','ctc']:
    groups=defaultdict(lambda:np.zeros(2))
    for x in panel:
        i=int(x['index'])
        if x['method']==name and i in test:
            assert x['lang']==meta[i]['lang'] and int(x['words'])==len(meta[i]['reference'].split())
            if name=='greedy':assert int(x['edits'])==base[i]
            groups[meta[i]['group']]+=[int(x['edits'])-base[i],int(x['words'])]
    result[name]=ci(groups)
xs=read('cross_scores')
b={x['i']:sum(x[k] for k in 'SDI') for x in xs if x['arm']=='avg'}
for lang in ['en','hi','hi-en']:
    for arm in ['enc50','anchor']:
        groups=defaultdict(lambda:np.zeros(2))
        for x in xs:
            if x['arm']==arm and x['lang']==lang:
                groups[cross[x['i']]['group']]+=[sum(x[k] for k in 'SDI')-b[x['i']],x['words']]
        result[lang+arm]=ci(groups)
for c in ['original','speech']:
    for scope in ['all','equal','same_script','same_script_equal']:
        groups=defaultdict(lambda:np.zeros(2))
        for x in read('pairs'):
            if x['kind']!='local' or x['c']!=c:continue
            if 'equal' in scope and x['delta_tokens']:continue
            if 'same_script' in scope and x['script_change']:continue
            groups[meta[x['i']]['group']]+=[int(x[c]>0),1]
        result[c+scope]=ci(groups)
print(result)
(p/'paired.json').write_text(json.dumps(result,indent=2))
