from pathlib import Path
import numpy as np,pandas as pd,json,soundfile as sf
from collections import Counter
p=Path(__file__).parent
df=pd.read_csv(p.parent/'model2_v5_english_investigation/clip_comparison.csv',keep_default_na=False)
meta={m['id']:m for m in map(json.loads,open('D:/STT-60db-data/packed/v1_cv27_india_dev.jsonl',encoding='utf8'))}
quality={'en_cv27:'+m['path']:m for m in map(json.loads,open('data/cv27_india_v2_quality.jsonl',encoding='utf8'))}
tok=json.load(open('tokenizers/cp_test4_v1.json',encoding='utf8'))['itos']
space=tok.index(' ')
def align(a,b):
 mat=[list(range(len(b)+1))]
 for i,x in enumerate(a,1):
  r=[i];m=mat[-1]
  for j,y in enumerate(b,1):r.append(min(r[-1]+1,m[j]+1,m[j-1]+(x!=y)))
  mat.append(r)
 i,j=len(a),len(b);ed=Counter();last='';run=0
 while i or j:
  if i and j and mat[i][j]==mat[i-1][j-1]+(a[i-1]!=b[j-1]):
   i-=1;j-=1;op='S' if a[i]!=b[j] else 'M'
   if op=='S':ed['spaceSub']+=int(space in (a[i],b[j]))
  elif i and mat[i][j]==mat[i-1][j]+1:
   i-=1;op='D';ed['spaceDel']+=int(a[i]==space)
  else:
   j-=1;op='I';ed['spaceIns']+=int(b[j]==space)
  run=run+1 if last==op else 1;last=op
  if run==3:ed[op+'run']+=1
  ed[op]+=1
 return {'token_'+k:ed[k] for k in ['D','I','S','spaceDel','spaceIns','spaceSub','Drun','Irun']}
rows=[]
for key in df.id:
 m=meta[key];q=quality[key]
 try:
  info=sf.info(m['audio_src']);raw=info.frames/info.samplerate;sr=info.samplerate
 except Exception:raw=sr=np.nan
 rows.append(dict(raw_seconds=raw,raw_sr=sr,age=m.get('age'),gender=m.get('gender'),snr=q['snr_db'],active=q['active_frac'],start=q['starts_mid_speech'],end=q['ends_mid_speech']))
df=pd.concat([df,pd.DataFrame(rows)],axis=1)
print('raw',df.raw_seconds.count(),(df.raw_seconds-df.seconds).abs().describe())
for u in ('36200','36450'):
 tr=json.load(open(p/f'trace{u}.json'))
 rows=[]
 for key,s,w in zip(df.id,df.seconds,df.words):
  d=tr[key];f=d['encoder'];ev=d['events'];h=[k for t,k in ev if k];ts=[t for t,k in ev if k];ct=Counter(ts)
  ref=d['ref_tokens'];n=len(h);z=len(ev)-n
  assert len(set(t for t,k in ev))==f
  rows.append(dict(tokens=n,blanks=z,blank_share=z/len(ev),silent=f-len(ct),multi=sum(x>=2 for x in ct.values()),burst3=sum(x>=3 for x in ct.values()),cap=sum(x==5 for x in ct.values()),tps=n/s,tpw=n/w,spaces=h.count(space),repeat=sum(x==y for x,y in zip(h,h[1:])),first=ts[0],tail=f-1-ts[-1],early=sum(t<f/2 for t in ts)/n,empty_half=int(ts[0]>=f/2),short=int(n*2<len(ref)),**align(ref,h)))
 if u=='36200':
  for k in ['frames','encoder']:df[k]=[tr[i][k] for i in df.id]
 else:assert all(tr[i]['encoder']==l for i,l in zip(df.id,df.encoder))
 df=pd.concat([df,pd.DataFrame(rows).add_suffix(u)],axis=1)
df['wps']=df.words/df.seconds;df['cpf']=df.chars/df.frames
df['bucket']=np.select([df.seconds<2,df.seconds<4,df.seconds<5.5,df.seconds<=6],['lt2','2to4','4to5.5','5.5to6'],'gt6')
df['shortwords']=df.words<=10
df['matched']=df.seconds.between(5.5,6)
for k in ['seconds','words','wps','snr']:df[k+'Q']=pd.qcut(df[k],4,duplicates='drop').astype(str)
df.to_csv(p/'paired.csv',mode='x',index=False)
summary=[]
for col in ['source','bucket','secondsQ','wordsQ','wpsQ','snrQ','speaker','gender','age','start','end','matched','shortwords']:
 for label,g in df.groupby(col,dropna=False):
  r=dict(group=col,label=label,n=len(g),words=g.words.sum(),chars=g.chars.sum(),seconds=g.seconds.sum(),frames=g.frames.sum(),encoder=g.encoder.sum())
  for u in ['36200','36450']:
   for k in rows[0]:
    v=g[k+u];r[k+u]=v.mean() if k in ['first','tail','early','blank_share','tps','tpw'] else v.sum()
   for k in ['errors','C','S','D','I']:
    r['word_'+k+u]=g[k+u].sum()
  for k in ['errors','C','S','D','I']:
   r[k]=g[k+'_delta'].sum();r[k+'pp']=100*r[k]/r['chars' if k=='C' else 'words']
  summary.append(r)
s=pd.DataFrame(summary);s.to_csv(p/'groups.csv',mode='x',index=False)
print(s.iloc[0,:71].to_string())
print(s[s.group.isin(['bucket','secondsQ','wordsQ','matched','shortwords'])][['label','n','words','errorspp','Cpp','S','D','I','tokens36200','tokens36450']].round(3).to_string(index=False))

