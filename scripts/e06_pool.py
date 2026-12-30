from e06_diag import *
from collections import defaultdict
def audit():
 used=set();text=set();dig=set();group=defaultdict(Counter);src=defaultdict(Counter)
 for r in read(root/'data/manifests/model2_v5_train_manual_filtered.jsonl'):
    used.add(r['group']);text.add(r['text']);group[r['language']][r['group']]+=r['n'];src[r['language']][r['source']]+=r['n']
 for l,a in group.items():print(l,len(a),sum(v for k,v in a.most_common(10))/sum(a.values()),src[l].most_common(1))
 for r in csv.DictReader(open('reports/model2_v5_all_scores.csv',encoding='utf-8-sig')):dig.add(r['digest'])
 bank=np.load(p/'dev_audio.npz')
 panel=json.loads((d/'panel.json').read_text())
 env=[]
 for r in panel:
    used.add(r['group'])
    pcm=bank[r['id']] if r['part']=='dev' else samples(r)
    a=pcm.astype(float)
    v=np.array([np.sqrt(np.mean(z*z)) for z in np.array_split(a,128)])
    env.append((v-v.mean())/np.linalg.norm(v-v.mean()))
 corr=np.array(env)@np.array(env).T
 print('max envelope correlation',np.triu(corr,1).max(),'pairs >=.98',np.sum(np.triu(corr,1)>=.98))
 for f in [root/'experiments/v5/v5_dev_vaani.jsonl',root/'reports/E05/reserved.jsonl',root/'reports/E03/cross_source.jsonl']:
    used.update(r['group'] for r in read(f))
 pool=[]
 for k in ['v3_eval_nisp','v1_cv27_india_dev','v1_test_kathbath','v1_test_lahaja','v1_test_mucs','v1_test_svarah','C:/STT-60db-data-c/packed/v3_vaani_eval']:
    for r in read(base/(k+'.jsonl')):
        if r['group'] in used or not r['group'] or r['text'] in text or not r['text'] or not 16000<=r['n']<=160000:continue
        if r['language'] not in langs:continue
        if r['language']=='hi-en' and not(re.search('[a-z]',r['text']) and re.search('[\u0900-\u097f]',r['text'])):continue
        pool.append(dict(r,pcm_set=r.get('pcm_set',k),fast=rate(r)>=3.5))
 rng=random.Random(608);rng.shuffle(pool);pool.sort(key=lambda r:not r['fast'])
 n=Counter();b=Counter()
 with (d/'candidates.jsonl').open('w') as out:
    for r in pool:
        key=r['language'],r['fast']
        if r['group'] in used or n[key]>=100 or b[key,r['source']]>=60:continue
        pcm=samples(r);h=hashlib.blake2b(pcm,digest_size=16).hexdigest()
        if h in dig or np.max(np.abs(pcm.astype(float)))<100:continue
        dig.add(h);used.add(r['group']);b[key,r['source']]+=1;n[key]+=1
        print(json.dumps(dict(r,digest=h)),file=out)
 print(n,b)
if __name__=='__main__':audit()
