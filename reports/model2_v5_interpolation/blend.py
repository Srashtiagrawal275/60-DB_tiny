from scripts.v5_p250_eval import *
import time
out=Path(__file__).parent
def save(name,obj):
 with (out/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False)
torch.set_num_threads(2)
cfg=yaml.safe_load(CFG.read_text())
assert sha(CFG)=='34b3e48a1df3b390ae2e79c5fafcc0c9555874702df4e9e193dcef19e54368cf'
paths=[INIT,P/'kaggle/model2_v5_p250_u036450.ckpt',TOKEN,ROOT/cfg['normalization']['implementation']]
hashes=[sha(p) for p in paths]
assert hashes==[cfg['weights']['sha256'],list(rows(P/'kaggle/pilot.jsonl'))[-2]['sha256'],cfg['tokenizer']['sha256'],cfg['normalization']['sha256']]
a,b=[torch.load(p,map_location='cpu',weights_only=False) for p in paths[:2]]
assert [a['state']['update'],b['state']['update']]==[36200,36450]
m=Zipformer2Transducer(80,101,**a['meta']['preset'])
x,y=a['model'],b['model']
for s in (x,y):m.load_state_dict(s,strict=True)
pars=set(dict(m.named_parameters()))
changed=[k for k in x if not torch.equal(x[k],y[k])]
print('changed',len(changed),'buffers',[k for k in changed if k not in pars][:8])
assert all(x[k].dtype==y[k].dtype and x[k].shape==y[k].shape for k in x)
assert all(x[k].is_floating_point() and torch.isfinite(x[k]).all() and torch.isfinite(y[k]).all() for k in changed)
assert torch.equal(x['cmvn_mean'],y['cmvn_mean']) and torch.equal(x['cmvn_std'],y['cmvn_std'])
tok=Tokenizer.load(TOKEN);view=copy.copy(tok);view.encode=lambda s:encode(tok,s)
m.cuda().eval();f=LogMel().cuda()
old=baseline()
save('inputs.json',dict(hashes=dict(zip(map(str,paths),hashes)),changed=len(changed),buffers=[k for k in changed if k not in pars]))
with torch.inference_mode():
 for i,name,limit in [(1,'v1_cv27_india_dev',90),(0,'v1_val',120)]:
  ds=PackedAudio(PD,name);pilot=json.loads((P/(name+'_final.json')).read_text())
  def check(res):assert [(r['id'],r['ref'],r['lang']) for r in res]==[(r['id'],r['ref'],r['lang']) for r in old[i]]
  check(pilot)
  for pct in [25,50,75]:
   target=f'{name}_{pct}.json'
   if (out/target).exists():check(json.loads((out/target).read_text(encoding='utf8')));continue
   m.load_state_dict({k:torch.lerp(x[k],y[k],pct/100) if k in pars else x[k] for k in x},strict=True)
   start=time.time()
   res=evaluate(m,f,ds,view,'cuda',limit,True,'rnnt')['hyps']
   check(res);save(target,res)
   print(name,pct,len(res),round(time.time()-start,2),wer([r['ref'] for r in res],[r['hyp'] for r in res]))
assert hashes==[sha(p) for p in paths]
save('verified.json',dict(unchanged=True))
