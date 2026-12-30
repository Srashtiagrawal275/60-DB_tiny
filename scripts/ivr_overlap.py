"""Compare Hindi IV-R with locally indexed originals. Aggregate output only."""
from ivr_metadata import cache, rev, digest, Path, json, pq
from collections import defaultdict,Counter
import re,ast

base=Path('D:/STT-60db-data')
packed=base/'packed'
def rows(p):
    with p.open(encoding='utf8') as f:
        yield from map(json.loads,f)
def key(path):
    return Path(path).stem.removesuffix('_enhanced')
orig={}
for p in (base/'raw/hi_indicvoices/hindi').glob('*.parquet'):
    t=pq.ParquetFile(p).read(columns=['audio_filepath.path','speaker_id','duration','text'])
    for i,d in enumerate(t.to_pylist()):
        orig[f'hi_indicvoices:hindi/{p.name}:{i}']=(key(d['audio_filepath']['path']),d['speaker_id'],d['duration'],digest(d['text']))
sets={}
def index(name,files):
    ids=set(); speakers=set(); texts=set()
    for p in files:
        for d in rows(p):
            if d['id'].startswith('hi_indicvoices:'):
                k,s,_,_=orig[d['id']]
                assert d['group']=='iv-spk:'+s
                ids.add(k);speakers.add(s)
            for field in ['text','text_norm','raw_text']:
                if d.get(field):texts.add(digest(d[field]))
    sets[name]=ids,speakers,texts
index('v5',[Path('data/manifests/model2_v5_train_manual_filtered.jsonl')])
index('v4',[packed/'v4_full_w4.jsonl'])
splits=ast.literal_eval(re.search(r'EVAL_SETS = (\[.*?\])',Path('scripts/m2_cleanup_proposal.py').read_text(encoding='utf8'),re.S)[1])
index('held',[packed/(s+'.jsonl') for s in splits]+[Path('experiments/v5/v5_dev_vaani.jsonl')])
local=defaultdict(list)
for k,s,d,h in orig.values():local[k].append((s,d,h))
def load(split,n):
    return [r for i in range(n) for r in json.loads((cache/f'{split}-{i:05}-of-{n:05}.json').read_text())]
test=load('test',2)
train=load('train',99)
sets['test']={key(r['p']) for r in test},{r['s'] for r in test},{h for r in test for h in r['hashes']}
def stats(rr):
    return [len(rr),round(sum(r['sec'] for r in rr)/3600,3),len({r['s'] for r in rr})]
def audit(rr,training=False):
    c=Counter(key(r['p']) for r in rr)
    buckets=defaultdict(list)
    for r in rr:
        k,s=key(r['p']),r['s']
        tags={'total',r['scenario']}
        if k in local:
            tags.add('local')
            if any(a==s and h in r['hashes'] for a,d,h in local[k]):tags.add('local_speaker_text')
            if any(a==s and abs(d-r['sec'])<.1 for a,d,h in local[k]):tags.add('local_duration')
        if c[k]>1:tags.add('repeat')
        if r['hashes'][1]!=r['hashes'][2]:tags.add('label_difference')
        for name,(ids,spk,texts) in sets.items():
            if k in ids:tags.add(name+'_id')
            if s in spk:tags.add(name+'_speaker')
            if any(h in texts for h in r['hashes']):tags.add(name+'_text')
        if training and not any(t.endswith(('_id','_speaker','_text')) or t=='repeat' for t in tags):
            tags.add('review')
            if k not in local:tags.add('review_outside_local')
        for t in tags:buckets[t].append(r)
    if training:
        review={d['p'] for d in buckets['review']}
        with (cache/'review_only.jsonl').open('w') as f:
            for i,d in enumerate(rr):
                if d['p'] in review:
                    f.write(json.dumps(dict(index=i,path=d['p'],speaker=d['s'],seconds=d['sec'],status='review_only'))+'\n')
    return {t:stats(v) for t,v in sorted(buckets.items())}
result=dict(revision=rev,units=['clips','hours','speakers'],local_rows=len(orig),train=audit(train,True))
sets.pop('test')
result['test']=audit(test)
Path('reports/phase1/ivr_overlap.json').write_text(json.dumps(result,indent=2))
print(result)

