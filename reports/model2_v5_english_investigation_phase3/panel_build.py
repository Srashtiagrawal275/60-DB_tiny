import hashlib,json, numpy as np,pandas as pd,soundfile as sf,itertools
from pathlib import Path
p=Path(__file__).parent
q=p.parent/'model2_v5_english_investigation_phase2'
b=Path('D:/STT-60db-data/packed')
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as fp:
  for block in iter(lambda:fp.read(2**20),b''):h.update(block)
 return h.hexdigest()
def read(f):return [json.loads(l) for l in open(f,encoding='utf8')]
a=json.load(open(p.parent/'model2_v5_english_investigation/audit.json'))
files={str(k):sha(k) for k in a if not k.isdigit()}
assert all(a[k]==h for k,h in files.items())
pilot=p.parent/'model2_v5_pilot250'
pre=json.load(open(pilot/'preflight.json'))
manifest=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
idx=b/'v1_cv27_india_dev.jsonl'
ds=read(idx)
for f in [manifest,pilot/'pilot.jsonl',pilot/'kaggle/pilot.jsonl',pilot/'preflight.json',q/'paired.csv',q/'trace36200.json',q/'trace36450.json',q/'replay.csv',q/'distribution.csv',p.parent/'v5_audio.jsonl',Path('data/cv27_india_v2_quality.jsonl')]+[b/(k+'.pcm') for k in set(m['pcm_set'] for m in ds)]:files[str(f)]=sha(f)
assert files[str(manifest)]==pre['config']['manifest']['sha256'] and files[str(pilot/'pilot.jsonl')]==pre['pilot_sha256']
assert len(ds)==400
def regions(z):
 return list(zip(np.flatnonzero(np.diff(np.r_[0,z.astype(int),0])==1).tolist(),np.flatnonzero(np.diff(np.r_[0,z.astype(int),0])==-1).tolist()))
def energy(x,s):
 x=x[:len(x)//s*s].reshape(-1,s)
 return 10*np.log10(1e-12+np.mean(x*x,axis=1))
rows=[];curves={}
for m in ds:
 key=m['id'];f=m['audio_src']
 raw,sr=sf.read(f,always_2d=True);raw=raw.mean(1)
 with open(b/(m['pcm_set']+'.pcm'),'rb') as fp:
  fp.seek(2*m['offset']);pcm=fp.read(m['n']*2)
 x=np.frombuffer(pcm,dtype='<i2').astype(float)/32768
 e=energy(x,160);orig=energy(raw,sr//100)
 thr=max(-55,np.percentile(e,90)-25)
 mask=e>=thr
 for i,j in regions(~mask):
  if i and j<len(e) and j-i<8:mask[i:j]=True
 for i,j in regions(mask):
  if j-i<4:mask[i:j]=False
 gaps=[(i,j) for i,j in regions(~mask) if i and j<len(e)]
 ratio=mask.mean();long=max([j-i for i,j in gaps]+[0])
 cat='uncertain' if not mask.any() or np.ptp(np.percentile(e,[10,90]))<10 else 'low' if ratio<.4 else 'substantial' if long>=30 else 'short' if gaps else 'continuous'
 sec=len(x)/16000;w=len(m['text'].split())
 rows.append(dict(id=key,speaker=m['group'],source=m['source'],split=m['cv_part'],gender=m.get('gender'),age=m.get('age'),audio_src=f,ref=m['text'],words=w,chars=len(m['text']),seconds=sec,original_seconds=len(raw)/sr,sr=sr,original_peak=max(abs(raw)),original_rms_db=10*np.log10(np.mean(raw**2)+1e-12),duration_bin=['<2','2-4','4-5.5','5.5-6','>6'][sum([sec>=2,sec>=4,sec>=5.5,sec>6])],word_bin=['1-3','4-6','7-10','11+'][sum([w>3,w>6,w>10])],activity=cat,ratio=ratio,threshold_db=thr,silence_s=(~mask).sum()/100,pauses=len(gaps),mean_pause_s=np.mean([j-i for i,j in gaps])/100 if gaps else 0,max_pause_s=long/100,intervals_10ms=json.dumps(gaps),original_sha256=sha(f),pcm_sha256=hashlib.sha256(pcm).hexdigest(),order=hashlib.sha256(('36200'+key).encode()).hexdigest()))
 curves[key]=dict(raw_db=orig.round(2).tolist(),packed_db=e.round(2).tolist(),active=regions(mask),gaps=gaps)
d=pd.DataFrame(rows)
# outcome-blind coverage first, then fill each speaker up to five
d['core']=False
keys=['duration_bin','word_bin','activity']
for _,g in sorted(d.groupby(keys),key=lambda x:len(x[1])):
 counts=d[d.core].speaker.value_counts()
 z=g.assign(used=g.speaker.map(counts).fillna(0)).sort_values(['used','order'])
 if z.used.iloc[0]<5:d.loc[z.index[0],'core']=True
for _,g in d.groupby('speaker'):
 z=g[~g.core].sort_values('order')
 d.loc[z.head(5-int(g.core.sum())).index,'core']=True
print(d.groupby('duration_bin').core.agg(['size','sum']),d[d.core].speaker.nunique(),d.activity.value_counts())
print(pd.crosstab(d.duration_bin,d.word_bin))
idxs=pd.MultiIndex.from_product([['<2','2-4','4-5.5','5.5-6','>6'],['1-3','4-6','7-10','11+'],['continuous','short','substantial','low','uncertain']],names=keys)
z=d.groupby(keys).agg(n=('id','size'),speakers=('speaker','nunique'),core=('core','sum')).reindex(idxs,fill_value=0)
print((z.n>0).sum(),(z.core>0).sum())
z.to_csv(p/'strata.csv',mode='x')
d.to_csv(p/'panel.csv',index=False,mode='x')
json.dump(curves,open(p/'energy.json','x'))
json.dump(files,open(p/'input_hashes.json','x'),indent=2)
