from audit_v5_tmp import *
from src.models.zipformer2.optim import ScaledAdam
from src.decoding.ctc import greedy_ids
import runpy
assert greedy_ids(torch.nn.functional.one_hot(torch.tensor([[2,2,0,2,3]]),4),torch.tensor([4]))==[[2,2]]
checks=runpy.run_path('tests/test_zipformer2.py')
for k in ['test_padding_invariance','test_blank_and_predictor_state','test_rnnt_loss_matches_bruteforce_tiny','test_chunk_boundary_causality','test_output_lengths_and_shapes']:
 checks[k]();print('PASS',k)
m.eval()
with torch.no_grad():
 x=torch.randn(1,205,80);l=torch.tensor([205]);a=m.encode(x,l)[0];x[:,109:]=torch.randn_like(x[:,109:]);b=m.encode(x,l)[0]
 print('future',float((a[:,:24]-b[:,:24]).abs().max()),float((a[:,24:]-b[:,24:]).abs().max()))
assert Path('reports/v5_readiness_val.json').exists()
ds.items=[]
with open('data/manifests/model2_v5_train_manual_filtered.jsonl',encoding='utf8') as inp:
 for line in inp:
  d=json.loads(line)
  if 44000<d['n']<65000 and 15<len(d['text'])<48:ds.items.append(d)
  if len(ds.items)==4:break
m.cuda();f.cuda();m.train();m.set_batch_count(36200)
opt=ScaledAdam(m.named_parameters(),lr=.001,clipping_scale=2.)
assert all(p.requires_grad for p in m.parameters()) and {id(p) for p in m.parameters()}=={id(p) for g in opt.param_groups for p in g['params']}
w=m.decoder.conv.weight;scaler=torch.cuda.amp.GradScaler(init_scale=128.)
for idx in [[0,1],[2,3]]:
 wav,l,y,u,_=collate(ds,idx,t);fl=feature_lengths(l);fe=f(wav.cuda());fl=fl.cuda();y=y.cuda();u=u.cuda()
 opt.zero_grad();prev=w.detach().clone()
 with torch.autocast('cuda'):r=m.loss(fe,fl,y,u);assert torch.allclose(r['total'],r['rnnt']+.3*r['ctc'])
 print('loss',fe.shape,m.output_lengths(fl),u,{k:v.item() for k,v in r.items()})
 scaler.scale(r['total']).backward();scaler.unscale_(opt)
 print('missing',sum(p.grad is None for p in m.parameters()),'grad',w.grad[:,:,:6].abs().max().item())
 assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
 print('unused',[k for k,p in m.named_parameters() if p.grad is None]);scaler.step(opt);scaler.update()
 assert all(torch.isfinite(p).all() for p in m.parameters())
 print('new taps changed',int((w[:,:,:6]!=prev[:,:,:6]).sum()),len(opt.state))

