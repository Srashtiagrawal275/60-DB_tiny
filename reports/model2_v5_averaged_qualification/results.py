import json,hashlib,numpy as np,pandas as pd
from pathlib import Path
from src.evaluation.metrics import edit_distance
from scripts.m2_cleanup_proposal import text_norm
from src.text.v5_p250 import canonical
p=Path(__file__).parent
def read(n):return json.loads((p/n).read_text(encoding='utf8'))
def align(a,b):
 prev=[(j,0,0,j) for j in range(len(b)+1)]
 for i,x in enumerate(a,1):
  r=[(i,0,i,0)]
  for j,y in enumerate(b,1):
   z=prev[j-1];d=prev[j];v=r[-1]
   r.append(z if x==y else min((z[0]+1,z[1]+1,z[2],z[3]),(d[0]+1,d[1],d[2]+1,d[3]),(v[0]+1,v[1],v[2],v[3]+1),key=lambda a:a[0]))
  prev=r
 return prev[-1]
def score(a,b):
 e,s,d,i=align(a.split(),b.split());w=len(a.split());c=len(a.strip());ce=edit_distance(a.strip(),b.strip())
 return dict(words=w,chars=c,edits=e,S=s,D=d,I=i,C=ce,empty=int(not b.strip()),repeats=sum(x==y for x,y in zip(b.split(),b.split()[1:])),WER=100*e/max(1,w),CER=100*ce/max(1,c))
def summarize(g):
 return dict(n=len(g),hours=g.seconds.sum()/3600,speakers=g.speaker.nunique(),**{k:int(g[k].sum()) for k in ['words','chars','edits','C','S','D','I','empty','repeats']},WER=100*g.edits.sum()/g.words.sum(),CER=100*g.C.sum()/g.chars.sum())
def group(g,keys):
 return [{**dict(zip(keys,k if isinstance(k,tuple) else [k])),**summarize(v)} for k,v in g.groupby(keys)]
def save(name,x):
 with (p/name).open('x',encoding='utf8') as f:json.dump(x,f,indent=2)
meta={v['id']:v for file in ['v5_dev_vaani.jsonl','cv28_india/v5_cv28_add.jsonl'] for v in map(json.loads,open('experiments/v5/'+file,encoding='utf8'))}
o=read('overlap.json')
ids=o['dev_clean_ids']+o['cv28_clean_ids']
models=['baseline','average']
pred=[{v['id']:v for v in read(k+'_dev.json')} for k in models]
assert all(set(t)==set(ids) for t in pred)
allr=[];paired=[]
for k in ids:
 m=meta[k];a=m['text'];sec=m['n']/16000
 base=dict(id=k,lang=m['language'],source=m['source'],speaker=m['group'],state=m.get('state'),gender=m.get('gender'),seconds=sec,wps=len(a.split())/sec,duration=['<2','2to4','4to5.5','5.5to6','>6'][sum([sec>=2,sec>=4,sec>=5.5,sec>6])])
 one=dict(**base,raw_text=m['raw_text'],reference=a)
 for name,pr in zip(models,pred):
  assert pr[k]['ref']==a and pr[k]['lang']==m['language']
  b=pr[k]['hyp'];one[name]=b
  for policy,aa,bb in [('strict',a,b),('reference_norm',text_norm(a),b),('unicode_nfc',canonical(a),canonical(b))]:
   sc=score(aa,bb)
   allr.append(dict(**base,model=name,policy=policy,**sc))
   if policy=='strict':one.update({name+'_'+key:value for key,value in sc.items()})
 for t in ['WER','CER','edits','S','D','I','C']:one['delta_'+t]=one['average_'+t]-one['baseline_'+t]
 paired.append(one)
df=pd.DataFrame(allr);wide=pd.DataFrame(paired);strict=df[df.policy=='strict']
wide.to_csv(p/'paired_scores.csv',index=False,mode='x')
pd.DataFrame(group(strict,['lang','source','speaker','model'])).to_csv(p/'speaker_scores.csv',index=False,mode='x')
pd.DataFrame(group(strict,['lang','duration','model'])).to_csv(p/'duration_scores.csv',mode='x',index=False)
rng=np.random.default_rng(36200);ci=[]
for scope,g in list(wide.groupby('lang'))+list(wide.groupby('source'))+[('en_short',wide[(wide.lang=='en')&(wide.seconds<4)]),('en_long',wide[(wide.lang=='en')&(wide.seconds>=4)])]:
 z=g.groupby('speaker')[['delta_edits','delta_C','baseline_words','baseline_chars']].sum().values
 n=len(z)
 v=np.vstack([rng.multinomial(n,[1/n]*n,size=500)@z for _ in range(20)])
 for i,metric in enumerate(['WER','CER']):
  l,h=np.percentile(100*v[:,i]/v[:,i+2],[2.5,97.5])
  ci.append(dict(scope=scope,metric=metric,clips=len(g),groups=n,delta=100*z[:,i].sum()/z[:,i+2].sum(),lo=l,hi=h,better=int(sum(z[:,i]<0)),worse=int(sum(z[:,i]>0))))
dec=[];perf={};st=read('new_stream.json');sm={r['id']:r for r in st['rows']}
for tag in ['greedy','beam','stream']:
 data=read('new_'+('greedy' if tag=='stream' else tag)+'.json')
 for r in data['trials']:
  h=sm[r['id']]['hyp'] if tag=='stream' else r['offline']
  dec.append(dict(model=tag,speaker=r['group'],lang=r['language'],seconds=r['seconds'],**score(r['ref'],h)))
 if tag!='stream':
  g=pd.DataFrame(data['trials'])
  perf[tag]=dict(peak_process_MiB=data['peak_process_MiB'],decoder_median_ms=g.decoder_ms.median(),decoder_p95_ms=g.decoder_ms.quantile(.95),decoder_rtf=g.decoder_ms.sum()/1000/g.seconds.sum(),total_rtf=g.total_s.sum()/g.seconds.sum())
perf['stream']=st['stats']
perf['matches']=sum(r['offline_match'] for r in st['rows'])
perf['one_shot']=sum(r['one_shot'] for r in st['rows'])
perf['scores']=group(pd.DataFrame(dec),['lang','model'])
save('decoder_comparison.json',perf)
res=dict(total=len(ids),hours=wide.seconds.sum()/3600,by_language=group(df,['lang','model','policy']),by_source=group(strict,['source','model']),bootstrap=ci,coverage=[dict(lang=l,states=g.state.nunique(),speakers=g.speaker.nunique(),wps_p10_p50_p90=g.wps.quantile([.1,.5,.9]).tolist(),min_s=g.seconds.min(),max_s=g.seconds.max()) for l,g in wide.groupby('lang')])
save('measured.json',res)
print(pd.DataFrame(res['by_language']).query("policy=='strict'").round(3).to_string(index=False))
print(pd.DataFrame(res['by_source'])[['source','model','n','WER','CER']].round(3))
print(pd.DataFrame(ci).query("metric=='WER'").round(3).to_string(index=False))
print(pd.DataFrame(perf['scores'])[['lang','model','WER','CER','D','I','repeats']].round(2))
print(perf['greedy'],perf['beam'],perf['matches'],perf['one_shot'])
