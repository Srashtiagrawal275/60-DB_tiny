"""Compare original recording coverage with the two actual E05 training schedules."""
from pathlib import Path
import collections,json,csv
p=Path('reports/E05')
out={}
for name in ('v5','repeat','diverse'):
    f=Path('data/manifests/model2_v5_train_manual_filtered.jsonl') if name=='v5' else p/(name+'.jsonl')
    stats=collections.defaultdict(collections.Counter)
    ids=collections.defaultdict(set);groups=collections.defaultdict(set)
    for r in map(json.loads,f.open(encoding='utf8')):
        l=r['language'];s=r['n']/16000;rate=len(r['text'].split())/s
        for bucket in ['all']+(['fast'] if rate>=3.5 else [])+(['under2s'] if s<2 else [])+(['fast_over4s'] if rate>=3.5 and s>=4 else []):
            k=l+'_'+bucket
            stats[k].update(clips=1,hours=s/3600)
            ids[k].add(r['id']);groups[k].add(r['group'])
    out[name]={k:dict(n=d['clips'],unique=len(ids[k]),groups=len(groups[k]),hours=round(d['hours'],4)) for k,d in stats.items()}
    print(name,{k:(d['unique'],d['groups'],d['hours']) for k,d in out[name].items() if 'fast' in k})
(p/'coverage.json').write_text(json.dumps(out,indent=2))
