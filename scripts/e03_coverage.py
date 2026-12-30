"""No recognizer used to filter training data. Use pinned prior labels for lexical exposure estimates."""
from e01_eval import *
from src.text.tokenizer import Tokenizer
from collections import defaultdict
import re
dest=root/'reports/E03'
t=Tokenizer.load(root/'tokenizers/cp_test4_v1.json')
m=root/'data/manifests/model2_v5_train_manual_filtered.jsonl'
assert hashlib.sha256(m.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
counts=Counter();sources=defaultdict(Counter);stats=defaultdict(Counter);groups=defaultdict(Counter)
ng=Counter()
rows,wav,sel,test,other=panel()
def contexts(words):
    p=['<s>']+words
    return list(zip(p,p[1:]))
keys=set(g for i in test for g in contexts(rows[i]['reference'].split()))
for r in map(json.loads,m.open(encoding='utf8')):
    lang=r['language'];s=r['text'];words=s.split();n=r['n']
    counts.update(words)
    ng.update(g for g in contexts(words) if g in keys)
    sources[lang][r['source']]+=n
    groups[lang][r['group']]+=n
    a=stats[lang];a['total']+=n
    if len(words)*16000>=3.5*n:a['fast']+=n
    if n<32000:a['short']+=1
    if s!=r['text_orig']:a['changed']+=1
    if re.search('[a-z]',s) and re.search('[\u0900-\u097f]',s):a['mixed']+=n
    a['clips']+=1
for l,a in stats.items():
    print(l,[(s,round(n/57600000,1)) for s,n in sources[l].most_common()],len(groups[l]),round(sum(v for _,v in groups[l].most_common(10))*100/a['total'],1),{k:round(v/57600000,2) if k in ('mixed','fast','total') else v for k,v in a.items()})
data=[]
for r in json.loads((out/'original.json').read_text()):
    if r['arm']!='avg':continue
    i=r['i'];ref=rows[i]['reference'].split();hyp=t.decode(r['ids']).split()
    for op,x,y,j in align(ref,hyp):
        if op=='I':continue
        data.append(dict(i=i,lang=rows[i]['lang'],n=counts[x],bigram=ng[contexts(ref)[j]],op=op,length=len(x),alt_n=counts[y]))
(dest/'coverage.json').write_text(json.dumps(data))
for l in ['all']+langs:
    a=[r for r in data if l=='all' or l==r['lang']]
    for label,fn in [('0',lambda r:r['n']==0),('1-19',lambda r:0<r['n']<20),('20-199',lambda r:20<=r['n']<200),('200+',lambda r:r['n']>=200),('unseen_pair',lambda r:not r['bigram']),('seen_pair',lambda r:r['bigram'])]:
        sub=[r for r in a if fn(r)]
        print(l,label,len(sub),sum(r['op']=='S' for r in sub),round(sum(r['op']!='M' for r in sub)*100/max(1,len(sub)),1))
print('substitute more frequent',sum(r['alt_n']>r['n'] for r in data if r['op']=='S'))
