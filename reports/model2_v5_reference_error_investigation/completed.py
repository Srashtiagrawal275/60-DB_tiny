from analysis import *
from review_live_v5 import state,metrics
raw=state.read_bytes()
d=json.loads(raw)
m=read(out/'microphones.csv')
assert d['order']==[v['id'] for v in m] and set(d['references'])==set(d['order']) and not d.get('drafts')
z=[];g=[]
for v in m:
    n=int(v['clip']);k=v['id'];ref=d['references'][k]
    assert sha(Path(v['path']))==v['sha256']
    if not ref:continue
    l='hi-en' if n in [2,3,10] else 'hi' if n in [8,9] else 'en'
    for policy in ['strict','app','normalized']:
        for cond in ['capture','filtered']:
            r,h=ref,v[cond]
            if policy!='strict':r,h=normalize(r),normalize(h)
            if policy=='normalized':r,h=text_norm(r),text_norm(h)
            ops=align(r.split(),h.split())
            c=collections.Counter(q[0] for q in ops)
            z.append(dict(clip=n,id=k,language_candidate=l,seconds=float(v['seconds']),band=band(float(v['seconds'])),policy=policy,condition=cond,reference=r,hypothesis=h,words=len(r.split()),chars=len(r),W=len(ops)-c['M'],C=edit_distance(r,h),I=c['I'],D=c['D'],S=c['S'],boundaries=len(list(boundaries(ops)))))
for policy in ['strict','app','normalized']:
    for cond in ['capture','filtered']:
        for group in ['all','en','hi','hi-en','<2','2-4','4-8','8-15','>15']:
            t=[v for v in z if v['policy']==policy and v['condition']==cond and group in ['all',v['language_candidate'],v['band']]]
            sums={q:sum(v[q] for v in t) for q in 'words chars W C I D S boundaries'.split()}
            if (policy,cond,group)==('app','capture','all'):assert [sums[q] for q in ['W','words','C','chars']]==d['totals']
            g.append(dict(policy=policy,condition=cond,group=group,n=len(t),seconds=round(sum(v['seconds'] for v in t),3),**sums,WER=round(100*sums['W']/sums['words'],2) if t else '',CER=round(100*sums['C']/sums['chars'],2) if t else ''))
for v in g:
    if v['group']=='all' or v['policy']=='app' and v['condition']=='capture' and v['n']: print(v)
(out/'completed_review.json').open('xb').write(raw)
write('completed_scores.csv',z);write('completed_summary.csv',g)
