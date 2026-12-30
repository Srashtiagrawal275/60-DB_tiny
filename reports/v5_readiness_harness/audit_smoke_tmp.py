from audit_v5_tmp import *
from src.models.zipformer2.optim import ScaledAdam,Eden
import yaml
p=Path(c['meta']['widened_from']['path'])
assert hashlib.sha256(p.read_bytes()).hexdigest()==c['meta']['widened_from']['sha256']
o=torch.load(p,map_location='cpu',weights_only=False)
print('old',o.keys(),o['state']['update'],o.get('sched'),o.get('scaler'),o.get('opt',{}).get('param_groups',[{}])[0].get('lr'))
old=Zipformer2Transducer(80,len(t),**o['meta']['preset']);old.load_state_dict(o['model']);old.eval();m.eval()
assert {**yaml.safe_load(open('configs/model_zipformer2.yaml'))['presets']['zf2_c17'],'context_size':8}==c['meta']['preset']
for k,v in c['model'].items():
 if k=='decoder.conv.weight':assert not v[:,:,:6].count_nonzero();v=v[:,:,6:]
 assert torch.equal(v,o['model'][k])
with torch.no_grad():
 h=torch.randint(2,101,(2000,8));h[::3,:7]=-1
 print('pred', (m._dec_step(h)-old._dec_step(h[:,-2:])).abs().max())
 for lang in ['hi','hi-en','en']:
  i=next(i for i,d in enumerate(ds.items) if d['language']==lang and 3.3<ds.seconds(i)<4.4)
  x=f(torch.tensor(ds.wav(i))[None]);L=x.size(1);fl=torch.tensor([L]);off,l=m.encode(x,fl);N=int(l);K=(N+7)//8
  assert old.greedy_rnnt(x,fl)==m.greedy_rnnt(x,fl)
  def run(packet):
   buf=x[:,:0];st=m.init_stream_state(1,'cpu');outs=[]
   for j in range(0,L,packet):
    buf=torch.cat([buf,x[:,j:j+packet]],1)
    while buf.size(1)>=45:
     y,st=m.forward_chunk(buf[:,:45],st);outs.append(y);buf=buf[:,32:]
   full=len(outs)
   while len(outs)<K:
    buf=torch.nn.functional.pad(buf,(0,0,0,45-buf.size(1)),value=-13.81551)
    y,st=m.forward_chunk(buf,st);outs.append(y);buf=buf[:,32:]
   assert st[-1].item()==16*K
   return torch.cat(outs,1),full
  a,q=run(17);b,_=run(53)
  def dec(z,n):return m._greedy_frames(z,torch.tensor([n]),m.init_decoder_state(1,'cpu'),5)['hyps']
  print(lang,i,L,N,K*8,q,'packet',float((a-b).abs().max()),'prefix',float((a[:,:8*q]-off[:,:8*q]).abs().max()),'tail',float((a[:,:N]-off).abs().max()),'same',dec(a,N)==dec(off,N),'extra',dec(a,N)!=dec(a,K*8))
print('done stream')
