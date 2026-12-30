from e03_holdout import *
from replay_hain import encode,TOK
from src.text.tokenizer import Tokenizer
dest=Path('reports/E04')
dest.mkdir(exist_ok=True)
def storefile(name,b):
    path=dest/name
    if path.exists():assert b==path.read_bytes()
    else:path.write_bytes(b)
def main():
    tok=Tokenizer.load(TOK)
    m=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
    assert hashlib.sha256(m.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    used=set()
    for path in [Path('reports/original_pilot.jsonl'),out/'cross_source.jsonl',Path('experiments/v5/v5_dev_vaani.jsonl')]:
        used.update(r['id'] for r in read(path))
    groups={r['group'] for path in [out/'cross_source.jsonl',Path('experiments/v5/v5_dev_vaani.jsonl')] for r in read(path)}
    hist=collections.Counter()
    for r in read(m):hist.update(r['text'].split())
    rng=random.Random(7301)
    by=collections.defaultdict(list)
    for r in read(m):
        if r['id'] in used or r['group'] in groups or not 16000<=r['n']<=112000:continue
        text=r['text']
        if not r.get('raw_text') or text!=r['text_orig'] or not text or len(text)>112 or 1 in encode(tok,text):continue
        words=text.split()
        if any(hist[w]<2 for w in words):continue
        rate=len(words)*16000/r['n']
        b='short' if r['n']<48000 else 'fast' if rate>=3.2 else 'tail' if min(hist[w] for w in words)<200 else 'base'
        by[r['language'],r['source'],b].append(r)
    mix={'en':['en_cv21_india','en_nisp','en_nptel','vaani_en'],
         'hi':['hi_indicvoices','hi_kathbath','vaani_hi','hi_cv27'],
         'hi-en':['hien_mucs_v1','vaani_hi-en','hien_mucs_v1','vaani_hi-en']}
    for a in by.values():rng.shuffle(a)
    selected=[];seen=set();exposure=collections.Counter();packs=collections.defaultdict(dict)
    for step in range(64):
        for l,src in mix.items():
            for k,s in enumerate(src):
                b=['base','short','fast','tail'][(step+k)%4]
                def choose():
                    for cap in [1,2,4,8]:
                        for bb in dict.fromkeys([b,'base','tail','fast','short']):
                            a=by[l,s,bb]
                            for j in range(len(a)-1,-1,-1):
                                if exposure[a[j]['group']]>=cap:continue
                                r=a.pop(j)
                                sig=inspect(r)
                                if sig['rail']>.01 or sig['db']< -55 or sig['digest'] in seen:continue
                                seen.add(sig['digest']);exposure[r['group']]+=1
                                return dict(r,**sig,bucket=bb,step=step+1)
                    raise RuntimeError((l,s,b))
                row=choose()
                packs[row['pcm_set']][row['id']]=row
                selected.append(row)
    for key,pick in packs.items():
        for orig in read(base/(key+'.jsonl')):
            r=pick.pop(orig['id'],None)
            if r:assert all(orig[k]==r[k] for k in ['text','raw_text','offset','n'])
        assert not pick
    assert len(seen)==768
    for step in range(64):
        for lang in mix:
            block=[r for r in selected if r['step']==step+1 and r['language']==lang]
            assert len(block)==4
            a=block[(step//4+step)%4]
            a.update(noise=['PRESTO','TCAR','OMEETING','DWASHING','speech'][(step+list(mix).index(lang))%5],snr=[12,15,18][(step+list(mix).index(lang))%3])
    print('groups',len(exposure),'max',max(exposure.values()),'hours',sum(r['n'] for r in selected)/57600000,collections.Counter(r['bucket'] for r in selected))
    storefile('train.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected).encode())
if __name__=='__main__':main()
