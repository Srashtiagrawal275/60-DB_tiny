from pathlib import Path
from collections import Counter
import json,pandas as pd,numpy as np,itertools
p=Path(__file__).parent;q=p.parent/'model2_v5_english_investigation_phase2'
d=pd.read_csv(p/'panel.csv',keep_default_na=False)
z=pd.read_csv(q/'paired.csv',keep_default_na=False).set_index('id')
cur=json.load(open(p/'energy.json'))
us=['36200','36450']
tr=[json.load(open(q/('trace'+u+'.json'))) for u in us]
tok=json.load(open('tokenizers/cp_test4_v1.json',encoding='utf8'))['itos']
fun=set('a an the to of at on in by up as or and but for so if is am be are was do did has had can may it he we i me my us you she her his its him our not no out off too'.split())
def align(a,b,rev=False):
 mat=[list(range(len(b)+1))]
 for i,x in enumerate(a,1):
  v=[i];r=mat[-1]
  for j,y in enumerate(b,1):v.append(min(r[j-1]+(x!=y),r[j]+1,v[-1]+1))
  mat.append(v)
 i,j=len(a),len(b);out={}
 while i or j:
  if rev and i and mat[i][j]==mat[i-1][j]+1:i-=1;out[i]=('D',None)
  elif i and j and mat[i][j]==mat[i-1][j-1]+(a[i-1]!=b[j-1]):
   i-=1;j-=1;out[i]=('M' if a[i]==b[j] else 'S',j)
  elif i and mat[i][j]==mat[i-1][j]+1:i-=1;out[i]=('D',None)
  else:j-=1
 return out
def runs(seq):return [len(list(g)) for k,g in itertools.groupby(seq) if k]
em=[];ins=[];wr=[];timeline=[]
for m in d.itertuples():
 id=m.id;r=z.loc[id];ref=m.ref;w=ref.split()
 assert ref==r.ref and m.speaker==r.speaker
 a=dict(id=id,short=m.seconds<4,core=m.core,category=r.category,speaker=m.speaker,seconds=m.seconds,ref=ref,baseline=r['36200'],pilot=r['36450'],audio=m.audio_src,activity=m.activity,ratio=m.ratio,pauses=m.intervals_10ms,D_delta=r.D_delta,errors_delta=r.errors_delta)
 maps=[];events=[];word=[];alt=[];merges=[];cc=cur[id]
 for u,hist in zip(us,tr):
  t=hist[id];N=t['encoder'];ev=t['events'];h=r[u]
  pairs=[(f,tok[k]) for f,k in ev if k];events.append(pairs)
  assert ''.join(c for f,c in pairs)==h and N==r.encoder
  count=Counter(f for f,c in pairs);seq=[count[i] for i in range(N)];bur=runs(seq)
  mat=align(w,h.split());word.append(mat);alt.append(align(w,h.split(),True))
  assert sum(k=='D' for k,j in mat.values())==r['D'+u]
  maps.append(align(ref,h))
  merges.append({i for i in range(len(w)-1) if w[i]+w[i+1] in h.split()})
  bm=dict(id=id,short=a['short'],update=u,encoder=N,decisions=len(ev),nonblank=len(pairs),blank=len(ev)-len(pairs),blank_only=seq.count(0),spaces=h.count(' '),tps=len(pairs)/m.seconds,spaces_per_word=h.count(' ')/len(w),max_per_frame=max(seq),multi=sum(k>=2 for k in seq),burst_count=len(bur),burst_max=max(bur,default=0),consecutive_pairs=sum(k-1 for k in bur),length_ratio=len(pairs)/len(t['ref_tokens']),first=min(count),last=max(count),tail=N-1-max(count))
  for reg in ['start','middle','end','near_pause','away','quiet','loud']:
   for k in ['frames','tokens','spaces','blankonly']:bm[reg+'_'+k]=0
  for j in range(N):
   pos=(j+.5)/N;ix=int(pos*len(cc['packed_db']))
   near=any(l-10<=ix<e+10 for l,e in cc['gaps'])
   low=cc['packed_db'][ix]<m.threshold_db
   for reg in ['start' if pos<.2 else 'end' if pos>=.8 else 'middle','near_pause' if near else 'away','quiet' if low else 'loud']:
    for k,v in zip(['frames','tokens','spaces','blankonly'],[1,count[j],sum(f==j and c==' ' for f,c in pairs),int(count[j]==0)]):bm[reg+'_'+k]+=v
  em.append(bm)
  a['deleted_'+u]=' | '.join(str(i+1)+' '+w[i] for i in range(len(w)) if mat[i][0]=='D')
  a['space_del_after_word_'+u]=','.join(str(ref[:i].count(' ')+1) for i,c in enumerate(ref) if c==' ' and maps[-1][i][0]=='D')
  a['trace_'+u]=json.dumps(pairs,ensure_ascii=False)
 lost=[];new=[]
 for i,c in enumerate(ref):
  if c==' ' and maps[0][i][0]=='M' and maps[1][i][0]!='M':
   f=events[0][maps[0][i][1]][0];lost.append([ref[:i].count(' ')+1,f,maps[1][i][0]])
 a['lost_space_after_word_baseline_frame_op']=json.dumps(lost)
 for i,x in enumerate(w):
  old=word[0][i][0];now=word[1][i][0]
  loc='first' if i==0 else 'last' if i==len(w)-1 else 'middle'
  merge=bool({i-1,i}&(merges[1]-merges[0]))
  changed=now=='D' and old!='D'
  if changed:new.append(str(i+1)+' '+x)
  wr.append(dict(id=id,speaker=m.speaker,short=a['short'],idx=i+1,word=x,function=x in fun,location=loc,old=old,new=now,newD=changed,delta=int(now=='D')-int(old=='D'),alt_delta=int(alt[1][i][0]=='D')-int(alt[0][i][0]=='D'),exact_concat=merge,stable=now==alt[1][i][0] and old==alt[0][i][0]))
 a['new_deletions']=' | '.join(new);a['new_exact_join']=' | '.join(str(i+1)+' '+w[i]+'+'+w[i+1] for i in sorted(merges[1]-merges[0]))
 a['evidence']='exact adjacent spelling joined' if a['new_exact_join'] else 'lost aligned space, letters may differ' if lost else 'new word deletion without matched space loss' if new else 'comparison'
 a['confidence']='high for text pattern only' if a['new_exact_join'] else 'alignment-dependent'
 a['audibility']='unverified';a['listen']=bool(new or lost or a['new_exact_join'] or r.D_delta>0)
 a['energy_p10_p50_p90_db']=json.dumps(np.percentile(cc['raw_db'],[10,50,90]).round(2).tolist())
 ins.append(a)
 for f in range(N):
  xx=[''.join(c for j,c in pp if j==f) for pp in events]
  timeline.append(dict(id=id,frame=f,baseline=xx[0],pilot=xx[1],normalized_position=(f+.5)/N))
e=pd.DataFrame(em);a=pd.DataFrame(ins);w=pd.DataFrame(wr)
for data,name in [(e,'emission_comparison'),(a,'acoustic_inspection'),(w,'word_edits'),(pd.DataFrame(timeline),'frame_events')]:data.to_csv(p/(name+'.csv'),mode='x',index=False)
print(a.groupby(['short','category']).size(),a.groupby(['short','evidence']).size(),a.groupby('short').listen.sum())
print(w.groupby(['short','function']).agg(n=('idx','size'),delta=('delta','sum'),alt=('alt_delta','sum'),new=('newD','sum')))
print(w.groupby(['short','location']).agg(n=('idx','size'),delta=('delta','sum'),alt=('alt_delta','sum')))
print(w[w.newD].groupby('short').agg(n=('idx','size'),correct=('old',lambda x:sum(x=='M')),stable=('stable','sum'),join=('exact_concat','sum')))
print(e.groupby(['short','update']).sum(numeric_only=True).T.to_string())
print(e.groupby(['short','update'])[['tps','spaces_per_word','length_ratio','first','tail']].mean())
