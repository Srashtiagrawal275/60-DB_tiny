"""Build immutable speaker-separated evaluation and paired training plans from original PCM packs."""
import csv,json,hashlib,collections,random,re
from pathlib import Path
import numpy as np
base=Path('D:/STT-60db-data/packed')
out=Path('reports/E03')
def read(f):
    with f.open(encoding='utf8') as fp: yield from map(json.loads,fp)
def save(name,rows):
    path=out/(name+'.jsonl')
    data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
    if path.exists():assert data==path.read_bytes()
    else:path.write_bytes(data)
def samples(r):
    f=base/(r['pcm_set']+'.pcm')
    return np.memmap(f,dtype='<i2',mode='r',offset=r['offset']*2,shape=r['n'])
def inspect(r):
    x=samples(r)
    db=20*np.log10(1e-9+np.sqrt(np.mean((x.astype(float)/32768)**2)))
    rail=float(np.mean(abs(x.astype(float))>=32767))
    return dict(digest=hashlib.blake2b(x,digest_size=16).hexdigest(),db=round(db,2),rail=rail)
def main():
    rng=random.Random(7301)
    m=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
    assert hashlib.sha256(m.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    ids=set();train=set();texts=set()
    for r in read(m):
        train.add(r['group']);ids.add(r['id']);texts.add(r['text'])
    digest={r['digest'] for r in csv.DictReader(open('reports/model2_v5_all_scores.csv',encoding='utf-8-sig'))}
    assert len(digest)>170000
    candidates=collections.defaultdict(lambda:collections.defaultdict(list))
    for name in ['v3_eval_nisp','v1_test_lahaja','v1_test_mucs']:
        for r in read(base/(name+'.jsonl')):
            if r['id'] in ids or r['group'] in train or r['text'] in texts or not r['group']:continue
            if not 2<=r['n']/16000<=10 or not r['text']:continue
            if name=='v3_eval_nisp' and r['language']!='en':continue
            if name=='v1_test_mucs' and not(re.search('[a-z]',r['text']) and re.search('[\u0900-\u097f]',r['text'])):continue
            r.setdefault('pcm_set',name)
            candidates[r['language']][r['group']].append(r)
    trial=[]
    for lang,buckets in candidates.items():
        for b in buckets.values():rng.shuffle(b)
        gs=list(buckets);rng.shuffle(gs)
        order=[buckets[g][i] for i in range(10) for g in gs if len(buckets[g])>i]
        n=0
        for r in order:
            a=inspect(r)
            if a['digest'] in digest:continue
            trial.append(dict(r,**a))
            digest.add(a['digest']);n+=1
            if n==60:break
        print(lang,n,len(gs))
        assert n==60
    save('cross_source',trial)
if __name__=='__main__':main()
