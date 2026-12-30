"""E05: vary unique examples only. Match source, duration, rate bin and augmentation across arms."""
from e04_manifest import *
from collections import Counter,defaultdict
import csv
dest=Path('reports/E05')
dest.mkdir(exist_ok=True)
def save(name,obj):
    path=dest/name
    b=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in obj).encode()
    if path.exists():assert b==path.read_bytes()
    else:path.write_bytes(b)
    print(name,len(obj),hashlib.sha256(b).hexdigest(),flush=True)
def main():
    m=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
    assert hashlib.sha256(m.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    rng=random.Random(7302)
    tok=Tokenizer.load(TOK)
    old=list(read(Path('reports/original_pilot.jsonl')))+list(read(Path('reports/E04/train.jsonl')))
    forbidden={r['id'] for r in old}
    seen={r['group'] for r in read(out/'cross_source.jsonl')}
    seen.update(r['group'] for r in csv.DictReader(open('reports/model2_v5_streaming_parity/final_comparison.csv',encoding='utf-8-sig')))
    dev=list(read(Path('experiments/v5/v5_dev_vaani.jsonl')))
    extra={r['group'] for r in dev}
    tr_groups=set();tr_text=set();tr_ids=set()
    for r in read(m):
        tr_groups.add(r['group']);tr_text.add(r['text']);tr_ids.add(r['id'])
    seen.update(tr_groups)
    hashes={r['digest'] for r in csv.DictReader(open('reports/model2_v5_all_scores.csv',encoding='utf-8-sig'))}
    held=[]
    import numpy as np
    bank=np.load('reports/model2_v5_averaged_qualification/dev_audio.npz')
    for name,lang in [('v1_cv27_india_dev','en'),('v1_test_lahaja','hi'),('vaani','hi-en')]:
        candidates=defaultdict(list)
        for r in dev if name=='vaani' else read(base/(name+'.jsonl')):
            if r['language']!=lang or r['group'] in seen or r['id'] in tr_ids or r['text'] in tr_text:continue
            if 1<=r['n']/16000<=14 and r.get('raw_text'):candidates[r['group']].append(r)
        gs=list(candidates);rng.shuffle(gs)
        for v in candidates.values():rng.shuffle(v)
        use=[]
        for j in range(12):
            for g in gs:
                if j>=len(candidates[g]):continue
                r=candidates[g][j]
                if name=='vaani':
                    digest=hashlib.blake2b(bank[r['id']],digest_size=16).hexdigest()
                else:
                    r.setdefault('pcm_set',name)
                    digest=inspect(r)['digest']
                if digest in hashes:continue
                hashes.add(digest);use.append(dict(r,digest=digest))
                if len(use)==80:break
            if len(use)==80:break
        print('hold',lang,len(use),len(set(r['group'] for r in use)),flush=True)
        assert len(use)==80
        held.extend(use)
    save('reserved.jsonl',held)
    seen.update(r['group'] for r in held)
    by=defaultdict(list)
    # Read source pack rows directly, keeping exact supplied strings and offsets.
    packs=defaultdict(dict)
    for r in read(m):
        if r['id'] in forbidden or r['group'] in extra or r['group'] in {a['group'] for a in held}:continue
        if not (16000<=r['n']<=128000 and r['raw_text'] and r['text']==r['text_orig'] and r['text'] and len(r['text'])<=130):continue
        packs[r['pcm_set']][r['id']]=r
    for key,pick in packs.items():
        for src in read(base/(key+'.jsonl')):
            r=pick.pop(src['id'],None)
            if not r or any(src[k]!=r[k] for k in ['text','raw_text','offset','n']):continue
            if 1 in encode(tok,r['text']):continue
            sec=r['n']/16000;rate=len(r['text'].split())/sec
            by[r['language'],r['source'],int(sec),rate>=3.2].append(r)
    for a in by.values():rng.shuffle(a)
    mix={'en':['en_cv21_india','en_nisp','en_nptel','vaani_en'],
         'hi':['hi_indicvoices','hi_kathbath','vaani_hi','hi_cv27'],
         'hi-en':['hien_mucs_v1','vaani_hi-en','hien_mucs_v1','vaani_hi-en']}
    count=Counter();blocks=[];seen_audio=set()
    for step in range(32):
        for lang,srcs in mix.items():
            for k,source in enumerate(srcs):
                slot=(step+k)%4
                duration=[2,4,5,6][slot]
                fast=slot==1
                keys=sorted([key for key,v in by.items() if key[:2]==(lang,source) and len(v)>=8],
                    key=lambda q:(abs(q[2]-duration)+2*(q[3]!=fast),-len(by[q])))
                chosen=[]
                for key in keys:
                    pool=by[key]
                    for cap in [1,2,4,8,16]:
                        for j in range(len(pool)-1,-1,-1):
                            if count[pool[j]['group']]>=cap:continue
                            r=pool.pop(j);a=inspect(r)
                            if a['digest'] in seen_audio or a['rail']>.01 or a['db']< -55:continue
                            seen_audio.add(a['digest']);count[r['group']]+=1
                            chosen.append(dict(r,**a,fast=key[3],duration_bin=key[2]))
                            if len(chosen)==8:break
                        if len(chosen)==8:break
                    if len(chosen)==8:break
                    chosen=[]
                assert len(chosen)==8,(lang,source)
                rng.shuffle(chosen)
                blocks.append(chosen)
    for arm in ['repeat','diverse']:
        plan=[]
        for epoch in range(8):
            for idx,block in enumerate(blocks):
                j=idx+epoch*384
                r=block[0 if arm=='repeat' else epoch]
                aug={}
                if (j%4)==((j//12+epoch)%4):
                    aug=dict(noise=['PRESTO','TCAR','OMEETING','DWASHING','speech'][(j//4)%5],snr=[12,15,18][(j//12+j//4)%3])
                plan.append(dict(r,**aug,step=j//12+1))
        save(arm+'.jsonl',plan)
        print(arm,len({r['digest'] for r in plan}),len({r['group'] for r in plan}),sum(r['n'] for r in plan)/57600000,sum(r['fast'] for r in plan),sum(r['n']<48000 for r in plan),sum('noise' in r for r in plan),flush=True)
if __name__=='__main__':main()
