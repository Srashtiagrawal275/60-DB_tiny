from soft_run import D,B
from score import rows,norm,stats,write,defaultdict,np,json
s=[r for r in rows('recording_predictions') if r['lang']=='en']
a={r['uid']:r for i in range(3) for r in map(json.loads,(D/f'part{i}.jsonl').read_bytes().splitlines())}
assert len(a)==len(s)==144 and set(a)=={r['uid'] for r in s}
rng=np.random.default_rng(809)
out=[]
with (D/'paired.jsonl').open('x',encoding='utf8') as f:
    for r in s:
        v=a[r['uid']]
        v.update(id=r['id'],group=r['group'],ref=r['ref'],base=r['results']['beam']['hyp'])
        v['scores']=[stats(norm(r['ref']),norm(v[k])) for k in ['base','hyp']]
        assert v['scores'][0]==r['results']['beam']['normalized']
        print(json.dumps(v,ensure_ascii=False),file=f)
for c in ['original','cafe','speech','en_speech','main']:
    rs=[r for r in s if (r['study']=='main' if c=='main' else r['condition']==c)]
    groups=sorted(set(r['group'] for r in rs));assert len(groups)==36
    idx=rng.integers(36,size=(5000,36))
    for k,den in [('WE','W'),('CE','C'),('S','W'),('D','W'),('I','W')]:
        x=np.zeros((36,3))
        for r in rs:
            b,h=a[r['uid']]['scores']
            x[groups.index(r['group'])]+=[b[k],h[k],b[den]]
        u,v,n=x.sum(0);z=x[idx].sum(1)
        lo,hi=np.percentile(100*(z[:,1]-z[:,0])/z[:,2],[2.5,97.5])
        out.append(dict(condition=c,metric=k,base=100*u/n,masked=100*v/n,delta=100*(v-u)/n,lo=lo,hi=hi))
        if k in ('WE','CE'):print(c,k,*[round(x,2) for x in list(out[-1].values())[2:]])
write(D/'scores.csv',out)

