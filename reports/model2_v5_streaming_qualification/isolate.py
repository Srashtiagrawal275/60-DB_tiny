from common_eval import *
import torch.nn.functional as F
def off(x):
 n=x.shape[1];return m.encoder(x.transpose(0,1),torch.tensor([n]),torch.zeros(1,n,dtype=torch.bool))[0].transpose(0,1)
def stream(x):
 states=m.init_stream_state(1,'cpu')[:-2];out=[];idx=0
 for part in x.split(16,dim=1):
  n=part.shape[1];mask=F.pad((torch.arange(128)<128-idx)[None],(0,n),value=False)
  y,l,states=m.encoder.streaming_forward(part.transpose(0,1),torch.tensor([n]),states,mask)
  out.append(y[:int(l[0])]);idx+=n
 return torch.cat(out,0).transpose(0,1)
def dec(x):return m._greedy_frames(x,torch.tensor([x.shape[1]]),m.init_decoder_state(1,'cpu'),5)['hyps'][0]
def arraydiff(x,y):return float((x-y).abs().max())
def obs(mod,acc):
 def hook(mod,inputs,output):acc.append(output.detach().clone())
 return mod.register_forward_hook(hook)
out=[]
with torch.inference_mode():
 for r in read(p/'trace.json')['records']:
  ds=PackedAudio(Path('D:/STT-60db-data/packed'),'v1_val' if r['lang']=='hi' else 'v1_cv27_india_dev')
  w=torch.tensor(ds.wav(next(i for i,v in enumerate(ds.items) if v['id']==r['id'])))
  s=V5Stream(m);emb=[];encs=[]
  hs=[obs(m.encoder_embed.out_norm,emb)]
  def capture(mod,inp,output):encs.append(inp[0].clone())
  hs.append(m.joiner.encoder_proj.register_forward_hook(capture))
  ids=s.push(w);buf=s.buf.clone();cache=s.enc[-2].clone()
  ids+=s.push(w[:0],final=True)
  for h in hs:h.remove()
  em=m.encoder_embed
  x=front(w[None]);xo,_=em(m._norm(x),torch.tensor([x.shape[1]]));xs=torch.cat(emb,1)
  assert xs.shape==xo.shape
  # Feed the two observed embedding sequences through the two unchanged encoder APIs.
  oo=off(xo);os=stream(xo);so=off(xs);ss=stream(xs)
  assert torch.equal(ss,torch.cat(encs,1)) and dec(ss)==ids and dec(oo)==offline(w)
  n=r['last_block'];right=em.convnext.padding[0]
  tail=front(buf[None]);ctx=front(F.pad(buf,(0,r['finish_feature_pad']))[None])
  c0=em.conv(m._norm(tail).unsqueeze(1));c1=em.conv(m._norm(ctx).unsqueeze(1))
  def project(z):
   z,_=em.convnext.streaming_forward(F.pad(z,(0,0,0,n+right-z.shape[2])),cache)
   return em.out_norm(em.out(z.transpose(1,2).flatten(2)))
  # Isolated computation at the front-end boundary, with identical history.
  e0,e1=project(c0),project(c1)
  dw=m.encoder.encoders[0].layers[0].conv_module1.depthwise_conv
  raw=[]
  def pre(mod,inp):raw.append(inp[0].clone())
  h=dw.register_forward_pre_hook(pre);off(xo);h.remove()
  a=raw[0];cwin=dw.kernel_size//2
  av=dw(a,chunk_size=16)[:,:,-n:]
  bv,_=dw.streaming_forward(a[:,:,-n:],a[:,:,-n-cwin:-n])
  pred=dw.chunkwise_conv(a[:,:,-n:])*(dw._get_chunk_scale(16)[:,:n]-dw._get_chunk_scale(n))
  result=dict(id=r['id'],tail_features=[tail.shape[1],ctx.shape[1]],tail_conv_lengths=[c0.shape[2],c1.shape[2]],tail_conv_common_max=arraydiff(c0,c1[:,:,:n]),tail_context_max=arraydiff(e0,e1),real_only_to_offline=arraydiff(e0,xo[:,-n:]),with_context_to_stream=arraydiff(e1,xs[:,-n:]),identical_input_depthwise_gap=arraydiff(av,bv),gap_residual=arraydiff(av-bv,pred),encoder_gaps=dict(offline_embedding_modes=arraydiff(oo,os),stream_embedding_modes=arraydiff(so,ss),offline_encoder_inputs=arraydiff(oo,so),stream_encoder_inputs=arraydiff(os,ss)))
  for name,t in [('OO',oo),('OS',os),('SO',so),('SS',ss)]:
   result[name]=tok.decode(dec(t))
  print({k:v if k not in ['OO','OS','SO','SS'] else [v==r['offline'],v==r['stream']] for k,v in result.items()})
  out.append(result)
save('isolation.json',out)
