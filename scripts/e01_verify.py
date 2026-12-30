"""Verify experiment integrity and create a compact result table from saved scores."""
from pathlib import Path
import csv,json,hashlib,collections
out=Path('reports/E01')
def read(k):return json.loads((out/(k+'.json')).read_text())
pool={r['id']:r for r in map(json.loads,open('reports/original_pilot.jsonl',encoding='utf8'))}
scores=list(csv.DictReader((out/'scores.csv').open()))
arms=['avg','enc0','enc25','enc50']
panel=read('panel')
meta=list(csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')))
assert not {meta[i]['group'] for i in panel['selection']}&{meta[i]['group'] for i in panel['test']}
assert len(set(panel['test']))==180
summary={}
for arm in arms[1:]:
    log=read(arm)
    n=log['selected']
    assert n==min(log['history'],key=lambda h:sum(h['val']))['step']
    plan=read(arm+'_manifest')[:8*n]
    assert len(plan)==8*n
    assert all(i in pool and pool[i]['text']==pool[i]['text_orig'] for i,k,s in plan)
    assert sum(k!='original' for i,k,s in plan)*100==len(plan)*int(arm[3:])
    assert all(10<=s<=19 for i,k,s in plan if k!='original')
    summary[arm]=dict(step=n,hours=sum(pool[i]['n'] for i,k,s in plan)/57600000,
        counts=collections.Counter(k for i,k,s in plan),
        sha256=hashlib.sha256((out/f'{arm}_{n}.pt').read_bytes()).hexdigest())
assert [i for i,*_ in read('enc25_manifest')][:256]==[i for i,*_ in read('enc0_manifest')]
assert all(a[0]==b[0] and (a[1]=='original' or a==b) for a,b in zip(read('enc25_manifest'),read('enc50_manifest')))
(out/'integrity.json').write_text(json.dumps(summary,indent=2))
with (out/'comparison.md').open('w',encoding='utf8') as f:
    print('# E01 development results\n\nWord error rates in percent. Intervals are paired 95% speaker-group bootstrap intervals for the change from V5, in percentage points. Negative changes favor the candidate. The same speakers appear across noise conditions.\n',file=f)
    for lang in ['all','en','hi','hi-en']:
        print('## '+lang+'\n\n| Condition | V5 | Clean | 25% noisy | 50% noisy |\n|---|---|---|---|---|',file=f)
        for c in dict.fromkeys(r['condition'] for r in scores):
            rows=[r for r in scores if r['condition']==c and r['language']==lang]
            assert [r['arm'] for r in rows]==arms
            vals=[r['WER']+('' if r['arm']=='avg' else ' ['+r['lo']+', '+r['hi']+']') for r in rows]
            print('| '+' | '.join([c]+vals)+' |',file=f)
        print(file=f)
print(summary)
