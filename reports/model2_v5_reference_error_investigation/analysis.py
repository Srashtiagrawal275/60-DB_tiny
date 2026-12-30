from micro import *
import re,collections
from review_live_v5 import normalize
from m2_cleanup_proposal import text_norm
from src.evaluation.metrics import edit_distance
a=out.parent/'model2_v5_averaged_qualification'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def lang(t):
    return ['other','latin','dev','mixed'][bool(re.search('[a-zA-Z]',t))+2*bool(re.search('[\u0900-\u097f]',t))]
def align(A,B):
    d=[list(range(len(B)+1))]
    for i,x in enumerate(A,1):
        v=[i]
        for j,y in enumerate(B,1):v.append(min(d[-1][j-1]+(x!=y),d[-1][j]+1,v[-1]+1))
        d.append(v)
    i,j=len(A),len(B);r=[]
    while i or j:
        if i*j and d[i][j]==d[i-1][j-1]+(A[i-1]!=B[j-1]):
            i-=1;j-=1;r.append(('M' if A[i]==B[j] else 'S',i,j,A[i],B[j]))
        elif i and d[i][j]==d[i-1][j]+1:i-=1;r.append(('D',i,j,A[i],''))
        else:j-=1;r.append(('I',i,j,'',B[j]))
    return r[::-1]
def boundaries(ops):
    i=0
    while i<len(ops):
        for n in [2,3]:
            block=ops[i:i+n]
            if len(block)!=n:continue
            p,q=[[v[k] for v in block if v[k]] for k in [3,4]]
            if min(len(p),len(q))==1 and max(len(p),len(q))==n and ''.join(p)==''.join(q):
                yield ('merge' if len(p)>1 else 'split',*ops[i][1:3],' '.join(p),' '.join(q));i+=n;break
        else:i+=1
def band(t):return ['<2','2-4','4-8','8-15','>15'][sum([t>=2,t>=4,t>8,t>15])]
def category(t):
    for k,v in cats.items():
        if t in v:return k
    if re.search("['’](s|t|ll|d|ve|re|m)$",t):return 'contraction_or_possessive'
    return 'remaining'
cats={k:v.split() for k,v in dict(article='a an the',be='is are was were am be been being',prep='to of in on for from with at by into as',have='has have had',aux='do does did will would shall should can could may might must',connector='and or but if so that then than while').items()}
def activity(x):
    db=10*np.log10(1e-12+(x[:len(x)//320*320].reshape(-1,320)**2).mean(1))
    mask=db>max(-50,db.max()-30)
    idx=np.where(mask)[0]
    return dict(active_s=round(.02*mask.sum(),3),first_energy_s=.02*idx[0] if len(idx) else '',last_energy_s=.02*(idx[-1]+1) if len(idx) else '',peak=float(abs(x).max()))
def run():
    data=np.load(a/'dev_audio.npz')
    preds={r['id']:r for r in json.load(open(a/'average_dev.json',encoding='utf8'))}
    votes={r['path']:r for r in csv.DictReader(open('experiments/v5/cv28_india/wanted.tsv',encoding='utf-8-sig'),delimiter='\t')}
    rows=[];events=[];freq=collections.defaultdict(collections.Counter)
    for t in read(a/'paired_scores.csv')+read(out/'microphones.csv'):
        k=t['id']
        if 'clip' in t:
            if not t['reference']:continue
            src='speaker' if t['clip']=='1' else 'saved_only'
            label=t['candidate'];hyp=t['capture'];path=t['path'];ref=t['reference']
            x,sr=sf.read(path,dtype='float32',always_2d=True)
            x=soxr.resample(x.mean(1),sr,16000)
        else:
            ref=t['reference'];hyp=t['average'];label=t['lang']
            assert (preds[k]['ref'],preds[k]['hyp'],preds[k]['lang'])==(ref,hyp,label)
            if k.startswith('vaani'):
                src='Vaani';path=str(a/'dev_audio.npz')+'#'+k;x=data[k].astype('float32')/32768
            else:
                file=k.split(':')[1];v=votes[file]
                assert v['up_votes']=='2' and v['down_votes']=='0' and v['sentence']==t['raw_text']
                src='CV28' if not file.endswith('18212576.mp3') else 'pool_overlap'
                path='D:/STT-60db-data/raw/en_cv28_india_v5/flac16k/'+file[:-4]+'.flac'
                x,sr=sf.read(path,dtype='float32');assert sr==16000
        sec=float(t['seconds']);assert abs(len(x)/16000-sec)<.0001
        base=dict(id=k,source=src,language=label,seconds=sec,band=band(sec))
        ac=activity(x)
        for policy in ['strict','normalized']:
            r,h=ref,hyp
            if policy!='strict':
                if 'clip' in t:r,h=normalize(r),normalize(h)
                r,h=text_norm(r),text_norm(h)
            A,B=r.split(),h.split();ops=align(A,B);bs=list(boundaries(ops))
            count=collections.Counter(z[0] for z in ops)
            edits=count['D']+count['S']+count['I']
            ce=edit_distance(r.strip(),h.strip())
            if policy=='strict' and 'average' in t:
                assert [edits,ce,count['D'],count['I'],count['S']]==[int(t['average_'+v]) for v in ['edits','C','D','I','S']],(r,h,edits,ce,t['average_C'],count)
            info=dict(**base,policy=policy)
            for op,i,j,u,v in ops+bs:
                if label=='en' and op in 'MSDI':
                    for group in ['word:'+ (u or v),'class:'+category(u or v)]:
                        freq[src,policy,group][op]+=1
                if op=='M':continue
                flag=''
                if op=='S' and lang(u)!=lang(v):flag='script shift'
                if i==len(A)-1 and j==len(B)-1 and op=='S' and u.startswith(v):flag+=' final prefix'
                events.append(dict(**info,ref_index=i,hyp_index=j,reference=u,prediction=v,operation=op,flag=flag,timestamp_s=''))
            rows.append(dict(**info,path=path,raw_reference=t.get('raw_text',ref),reference=r,hypothesis=h,ref_script=lang(r),hyp_script=lang(h),speaker=t.get('speaker',''),**ac,words=len(A),chars=len(r),word_errors=edits,char_errors=ce,I=count['I'],D=count['D'],S=count['S'],merge=sum(z[0]=='merge' for z in bs),split=sum(z[0]=='split' for z in bs)))
    write('recordings.csv',rows);write('errors.csv',events)
    z=[]
    for (s,p,k),c in sorted(freq.items()):
        n=c['M']+c['S']+c['D']
        z.append(dict(source=s,policy=p,term=k,reference_n=n,M=c['M'],S=c['S'],D=c['D'],I=c['I'],deletion_pct=round(100*c['D']/n,3) if n else ''))
    write('english.csv',z)
    tables=[];rng=np.random.default_rng(36200)
    for src in ['speaker','CV28','Vaani','saved_only']:
        for l in ['hi','hi-en','en']:
            for policy in ['strict','normalized']:
                group=[r for r in rows if (r['source'],r['language'],r['policy'])==(src,l,policy)]
                for b in ['all','<2','2-4','4-8','8-15','>15','<4','>8']:
                    g=[r for r in group if b=='all' or b==r['band'] or b=='<4' and r['seconds']<4 or b=='>8' and r['seconds']>8]
                    n=len(g);s=dict(source=src,language=l,policy=policy,band=b,n=n,seconds=round(sum(r['seconds'] for r in g),4),speakers=len(set(r['speaker'] for r in g if r['speaker'])))
                    for key in 'words chars word_errors char_errors I D S merge split'.split():s[key]=sum(r[key] for r in g)
                    s['boundary']=s['merge']+s['split']
                    if n>=30:
                        v=np.array([[r[key] for key in ['word_errors','words','char_errors','chars']] for r in g])
                        boot=np.vstack([v[rng.integers(n,size=(100,n))].sum(1) for _ in range(50)])
                    for m,key,den,i in [('WER','word_errors','words',0),('CER','char_errors','chars',2)]:
                        s[m]=round(100*s[key]/s[den],3) if n else ''
                        s[m+'_95']=' to '.join(str(round(y,2)) for y in np.percentile(100*boot[:,i]/boot[:,i+1],[2.5,97.5])) if n>=30 else ('small group' if n else 'no data')
                    tables.append(s)
    write('tables.csv',tables)
if __name__=='__main__':run()

