from scripts.v5_p250_eval import *
from pathlib import Path
import csv
out=Path(__file__).parent
ip=out.parent/'model2_v5_interpolation'
torch.set_num_threads(2)
read=lambda f:json.loads(f.read_text(encoding='utf8'))
hs=read(ip/'inputs.json')['hashes']
assert all(sha(Path(k))==h for k,h in hs.items())
review={}
for n in ['scores','uncertainty','paired']:
 with open(ip/(n+'.csv'),encoding='utf8') as fp:
  rec=list(csv.DictReader(fp));review[n]=dict(count=len(rec),sha256=sha(ip/(n+'.csv')))
  if n=='paired':assert len(rec)==11620 and sum(int(float(v['edits'])) for v in rec if v['pilot_pct']=='50' and v['lang']=='india')==1669
print(review)
paths=[INIT,P/'kaggle/model2_v5_p250_u036450.ckpt']
a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in paths]
assert [a['state']['update'],b['state']['update']]==[36200,36450]
preset=a['meta']['preset']
m=Zipformer2Transducer(80,101,**preset)
x,y=a['model'],b['model']
for v in (x,y):m.load_state_dict(v,strict=True)
pars=set(dict(m.named_parameters()))
assert all(torch.equal(x[k],y[k]) for k in x if k not in pars)
s={k:torch.lerp(x[k],y[k],.5) if k in pars else x[k] for k in x}
assert all(torch.isfinite(t).all() for t in s.values())
tok=Tokenizer.load(TOKEN);record=read(TOKEN)
meta=dict(preset=preset,sources=[dict(path=str(f.resolve()),sha256=sha(f),update=u) for f,u in zip(paths,[36200,36450])],formula='CPU torch.lerp(base, pilot, 0.5) for named parameters, identical baseline buffers',inference_only=True,n_mels=80,vocab_size=len(tok),tokenizer_sha256=sha(TOKEN),tokenizer={k:record[k] for k in ['name','version','mode','normalization','sha256_itos'] if k in record},parameters=sum(t.numel() for t in m.parameters()))
ck=out/'model2_v5_avg_36200_36450_50_50.ckpt'
with ck.open('xb') as fp:torch.save(dict(model=s,meta=meta,tokenizer=record),fp)
c=torch.load(ck,map_location='cpu',weights_only=True)
assert all(torch.equal(t,c['model'][k]) for k,t in s.items())
m.load_state_dict(s);m.cuda().eval()
n=Zipformer2Transducer(80,101,**c['meta']['preset']);n.load_state_dict(c['model'],strict=True);n.cuda().eval()
f=LogMel().cuda();checks=[]
with torch.inference_mode():
 for name,lang in [('v1_val','hi'),('v1_val','hi-en'),('v1_cv27_india_dev','en')]:
  ds=PackedAudio(PD,name)
  for i in [i for i,v in enumerate(ds.items) if v['language']==lang][:3]:
   feat=f(torch.tensor(ds.wav(i),device='cuda')[None]);l=torch.tensor([feat.shape[1]],device='cuda')
   assert torch.equal(m.encode(feat,l)[0],n.encode(feat,l)[0])
   assert m.greedy_rnnt(feat,l)==n.greedy_rnnt(feat,l)
   checks.append(ds.items[i]['id'])
assert all(sha(Path(k))==h for k,h in hs.items())
audit=dict(**meta,checkpoint=str(ck),sha256=sha(ck),bytes=ck.stat().st_size,all_tensors_bit_equal=True,encoder_and_greedy_exact=checks,review=review,torch=str(torch.__version__),source_hashes_verified=True)
with (out/'checkpoint_integrity.json').open('x') as fp:json.dump(audit,fp,indent=2)
print(audit['sha256'],preset)
