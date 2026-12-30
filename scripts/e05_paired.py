"""Secondary E05 paired summaries. WER deltas use shared words, group-clustered by recording group."""
from e05_parallel import configuration,p,conditions
import json,csv,numpy as np
from collections import defaultdict
rows=list(map(json.loads,(p/'reserved.jsonl').open(encoding='utf8')))
names=list(configuration())
picked=json.loads((p/'trained.json').read_text())['arms']
def fixed(k):return k if picked[k]['selected']==256 else k+'_fixed'
def selected(k):return k if picked[k]['selected'] else 'avg'
def read(a,c):
    return json.loads((p/f'locked_{a}_{c}.json').read_text())
records={(a,c):read(a,c) for a in names for c in conditions}
pairs=[(a,'avg') for a in names]+[(fixed('diverse'),fixed('repeat'))]
if (selected('diverse'),selected('repeat')) not in pairs:pairs.append((selected('diverse'),selected('repeat')))
def group_stats(ids,cs,a,b):
    agg=defaultdict(lambda:np.zeros(10))
    for i in ids:
        for c in cs:
            x=records[a,c][i];y=records[b,c][i]
            assert x['i']==y['i']==i and x['pcm']==y['pcm']
            agg[rows[i]['group']]+=np.array([x['words'],x['chars']]+[x[k] for k in ('S','D','I','CE')]+[y[k] for k in ('S','D','I','CE')])
    z=np.stack(list(agg.values()));n=len(z)
    w,ch,s,d,ins,ce,bs,bd,bi,bce=z.sum(0)
    t=np.random.default_rng(7302).multinomial(n,np.full(n,1/n),size=5000)@z
    we=z[:,2:5].sum(-1)-z[:,6:9].sum(-1)
    delta=100*(t[:,2:5].sum(-1)-t[:,6:9].sum(-1))/t[:,0]
    cdelta=100*(t[:,5]-t[:,9])/t[:,1]
    return [len(ids),n,int(w),int(ch),int((we<0).sum()),int((we>0).sum()),*[round(float(v),4) for v in
        [100*(s+d+ins)/w,100*ce/ch,100*s/w,100*d/w,100*ins/w,100*we.sum()/w,*np.percentile(delta,[2.5,97.5]),
        100*(ce-bce)/ch,*np.percentile(cdelta,[2.5,97.5])]]]
with (p/'paired.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('model,reference,language,condition,clips,groups,words,chars,groups_better,groups_worse,WER,CER,S,D,I,WER_delta,WER_low,WER_high,CER_delta,CER_low,CER_high'.split(','))
    for l in ['all','en','hi','hi-en']:
        for cond in conditions+['fast','noise_pool']:
            ids=[i for i,r in enumerate(rows) if l=='all' or r['language']==l]
            if cond=='fast':
                ids=[i for lang in ['en','hi','hi-en'] for i in sorted([j for j in ids if rows[j]['language']==lang],key=lambda j:len(rows[j]['text'].split())/rows[j]['n'])[-20:]]
            cs=['speech','cafe','traffic','office','kitchen'] if cond=='noise_pool' else ['original' if cond=='fast' else cond]
            for a,b in pairs:
                writer.writerow([a,b,l,cond,*group_stats(ids,cs,a,b)])
with (p/'paired.csv').open() as f:table={(r['model'],r['reference'],r['language'],r['condition']):r for r in csv.DictReader(f)}
for r in csv.DictReader((p/'locked_scores.csv').open()):
    own=table[r['arm'],r['reference'],r['lang'],r['slice']]
    for x,y in [('WER','WER'),('CER','CER'),('S','S'),('D','D'),('I','I'),('WER_delta','delta_pp'),('WER_low','lo'),('WER_high','hi')]:
        assert abs(float(own[x])-float(r[y]))<.0001,(r,x)
for a,b in pairs:
    if a==b:continue
    print(a,b)
    for c in ('original','fast','noise_pool','speech','fast_cafe'):
        z=table[a,b,'all',c]
        print(c,*[z[k] for k in ['WER','WER_delta','WER_low','WER_high','CER_delta']])
