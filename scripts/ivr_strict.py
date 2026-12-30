"""Conservative local IV-R exclusion pass. Never writes training manifests."""
import json, re, sys
from pathlib import Path
from collections import Counter, defaultdict
from ivr_metadata import cache, digest, pq
sys.path.insert(0,str(Path.cwd()))
from scripts.m2_cleanup_proposal import text_norm

def load(p):
    with p.open(encoding='utf-8-sig') as f:
        for l in f:
            if l.strip(): yield json.loads(l)

def stem(p):
    return Path(p).stem.removesuffix('_enhanced')

def parent(p):
    return stem(p).split('_chunk')[0]

def main():
    src=Path('D:/STT-60db-data')
    chosen={r['path'] for r in load(cache/'review_only.jsonl')}
    assert len(chosen)==5177
    pool=[]
    for f in sorted(cache.glob('train-*.json')):
        for i,r in enumerate(json.loads(f.read_text())):
            if r['p'] in chosen:pool.append(dict(r,shard=f.stem,row=i))
    assert len(pool)==len(chosen)
    raw=set();sp=set();parents=set();texts=set()
    for f in (src/'raw/hi_indicvoices/hindi').glob('*.parquet'):
        for d in pq.ParquetFile(f).read(columns=['speaker_id','audio_filepath.path','text','normalized','verbatim']).to_pylist():
            p=d['audio_filepath']['path']
            raw.add(stem(p));parents.add(parent(p));sp.add(d['speaker_id'])
            texts.update(digest(d[k]) for k in ['text','normalized','verbatim'] if d[k])
    flags=defaultdict(set)
    hashes=Counter(h for r in pool for h in set(r['hashes']))
    for r in pool:
        p=r['p']; tags=flags[p]
        if stem(p) in raw:tags.add('raw_chunk')
        if parent(p) in parents:tags.add('raw_parent')
        if r['s'] in sp:tags.add('raw_speaker')
        if texts.intersection(r['hashes']):tags.add('raw_text')
        if any(hashes[h]>1 for h in r['hashes']):tags.add('repeat_text')
    files=[p for root in [src/'packed',Path('C:/STT-60db-data-c/packed'),Path('data/manifests')] for p in root.glob('*.jsonl')]
    files.append(Path('experiments/v5/v5_dev_vaani.jsonl'))
    seen=set();groups=set(); hits=set();lines=0
    for f in files:
        for d in load(f):
            lines+=1
            groups.add(str(d.get('group','')).split(':')[-1])
            for k in ('text','raw_text','text_norm','text_orig','reference','transcript'):
                t=d.get(k)
                if not t or not isinstance(t,str) or t in seen:continue
                seen.add(t)
                if digest(t) in hashes:hits.add(digest(t))
                if 'ऀ'<=max(t)<='ॿ':
                    h=digest(text_norm(t))
                    if h in hashes:hits.add(h)
    for r in pool:
        if r['s'] in groups:flags[r['p']].add('manifest_speaker')
        if hits.intersection(r['hashes']):flags[r['p']].add('manifest_text')
    def stats(rr):return [len(rr),round(sum(d['sec'] for d in rr)/3600,4),len({d['s'] for d in rr})]
    remaining=[d for d in pool if not flags[d['p']]]
    res=dict(files=len(files),lines=lines,unique_strings=len(seen),raw_keys=len(raw),start=stats(pool),remaining=stats(remaining),
             reasons=Counter(t for tags in flags.values() for t in tags),
             label_differences=sum(r['hashes'][1]!=r['hashes'][2] for r in remaining),
             scenarios=Counter(d['scenario'] for d in remaining))
    print(res)
    (cache/'strict_review.json').write_text(json.dumps(remaining))
    Path('reports/phase1/ivr_strict.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
