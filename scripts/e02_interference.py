"""Check newly emitted wrong words against actual and shuffled background transcripts."""
from e01_train import *
from scripts.audit_v5_languages import align
from src.text.tokenizer import Tokenizer
from collections import Counter
tok=Tokenizer.load(root/'tokenizers/cp_test4_v1.json')
rows,wav,sel,test,other=panel()
groups={r['group'] for r in rows}
meta=[r for r in map(json.loads,(root/'experiments/v5/v5_dev_vaani.jsonl').open(encoding='utf8')) if r['group'] not in groups]
assert len(meta)==len(other)
def get(c):
    return {r['i']:r for r in json.loads((out/(c+'.json')).read_text()) if r['arm']=='avg'}
base=get('original')
speech=get('speech')
new=[];bags=[];strata=[];counts=Counter()
for i in test:
    ref=rows[i]['reference'].split()
    clean=tok.decode(base[i]['ids']).split()
    noisy=tok.decode(speech[i]['ids']).split()
    a=[op for op,x,y,j in align(ref,clean) if op!='I']
    b=[op for op,x,y,j in align(ref,noisy) if op!='I']
    counts.update(x+y for x,y in zip(a,b))
    wrong=[y for op,x,y,j in align(ref,noisy) if op in ('I','S') and y not in ref and y not in clean]
    new.append(wrong)
    remaining=len(wav[i]);bag=set();languages=[]
    for j in range(4):
        k=120+(i+j)%(len(other)-120)
        if remaining<=0:break
        bag.update(meta[k]['text'].split())
        languages.append(meta[k]['language'])
        remaining-=len(other[k])
    bags.append(bag)
    strata.append(tuple(sorted(languages)))
mat=np.array([[sum(w in bag for w in words) for bag in bags] for words in new])
rng=np.random.default_rng(33)
indices=np.arange(len(test))
# Shuffle complete bag assignments within target language to preserve target language balance.
null=[]
for _ in range(5000):
    perm=np.concatenate([rng.permutation(ix) for ix in np.split(indices,3)])
    null.append(mat[indices,perm].sum())
result=dict(new_words=sum(map(len,new)),matched=int(mat.trace()),shuffled_mean=np.mean(null),interval=np.percentile(null,[2.5,97.5]).tolist(),p=float((1+sum(v>=mat.trace() for v in null))/5001),transitions=counts)
print(result)
(root/'reports/E02/interference.json').write_text(json.dumps(result,indent=2))
