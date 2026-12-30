from setup_eval import *
from torch.nn import functional as F
rr=[]
with torch.inference_mode():
 for r in rows:
  if int(r['exact']):continue
  w=pcm(r);f=front(w[None])
  start=max(0,(len(w)-7440)//5120+1)*5120
  buf=w[start:];k=start//160
  extra=(-(len(buf)-400))%160
  real=front(buf[None]);old=front(F.pad(buf,(0,extra))[None])
  e=m.encoder_embed
  x=e.conv(m._norm(f).unsqueeze(1))
  tail=e.conv(m._norm(real).unsqueeze(1));plus=e.conv(m._norm(old).unsqueeze(1))
  v=tail.size(2);assert v==x.size(2)-k//2
  history=x[:,:,k//2-3:k//2]
  def sim(z):
   z,_=e.convnext.streaming_forward(F.pad(z,(0,0,0,v+3-z.size(2))),history)
   return e.out_norm(e.out(z.transpose(1,2).flatten(2)))
  ref=e(m._norm(f),torch.tensor([f.size(1)]))[0][:,-v:]
  def err(a,b):return float((a-b).abs().max())
  rec=dict(id=r['id'],tail_samples=len(buf),first_tail_hop=k,tail_frames=real.size(1),old_count=old.size(1),pad_samples=extra,extra_conv=plus.size(2)-v,real_gap=err(real,f[:,k:]),cmvn_gap=err(m._norm(real),m._norm(f[:,k:])),old_embedding_gap=err(sim(plus),ref),real_embedding_gap=err(sim(tail),ref))
  rr.append(rec)
 print('extra',sum(x['extra_conv'] for x in rr),'max',max(x['real_embedding_gap'] for x in rr),max(x['old_embedding_gap'] for x in rr))
 torch.manual_seed(17)
 results=[]
 for idx,stack in enumerate(m.encoder.encoders):
  ds=m.encoder.downsampling_factor[idx];size=16//ds
  layer=(stack if ds==1 else stack.encoder).layers[0]
  dw=layer.conv_module1.depthwise_conv
  a=torch.randn(1,dw.causal_conv.in_channels,3*size)
  for n in range(1,size+1):
   v=a[:,:,:size*2+n]
   exp=dw(v,chunk_size=size)[:,:,-n:]
   cache=F.pad(v[:,:,:-n],(dw.kernel_size//2-2*size,0))
   got,_=dw.streaming_forward(v[:,:,-n:],cache,scale_width=size)
   results.append(dict(stack=idx,width=size,valid=n,max_error=err(exp,got)))
 print('convolution',max(x['max_error'] for x in results if x['valid']==x['width']),max(x['max_error'] for x in results))
save('probe_after.json',dict(tails=rr,convolution=results))


