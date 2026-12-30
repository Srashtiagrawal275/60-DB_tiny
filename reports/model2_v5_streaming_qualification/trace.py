from common_eval import *
from collections import defaultdict
import sys
sys.path.insert(0,str(Path('scripts').resolve()))
from demo_ui import load
try:load(audit['checkpoint'],'cpu');app='loaded'
except Exception as e:app=type(e).__name__+' '+str(e)
print('app',app)
prior=read(q/'streaming_metrics.json')
targets=[r for r in read(q/'cpu_details.json') if not r['offline_match']]
assert len(targets)==2 and prior['offline_matches']==34
conv=m.encoder.encoders[0].layers[0].conv_module1
dw=conv.depthwise_conv
def cap(w,packet):
 s=V5Stream(m);d=defaultdict(list);hooks=[]
 for k,module,inp in [('feat',s.front,False),('cmvn',m.encoder_embed.conv,True),('embed',m.encoder_embed.out_norm,False),('enc',m.joiner.encoder_proj,True),('logit',m.joiner.output_linear,False),('causal',dw.causal_conv,False),('raw',dw.chunkwise_conv,False),('scaleout',conv.out_proj,True)]:
  def hook(mod,inputs,out,key=k,pre=inp):d[key].append((inputs[0] if pre else out).detach().clone())
  hooks.append(module.register_forward_hook(hook))
 ids=[];stages=[];hashes=[]
 try:
  if not packet:
   ft=s.front(w[None]);ids=m.greedy_rnnt(ft,torch.tensor([ft.shape[1]]))[0]
  else:
   for z in w.split(packet):
    old=s.frames;ids+=s.push(z)
    assert s.samples==len(w[:s.samples]) and torch.equal(s.buf,w[s.frames//8*5120:s.samples])
    assert int(s.enc[-1][0])==2*s.frames
    if old!=s.frames:
     hashes.append(hashlib.sha256(b''.join(t.numpy().tobytes() for t in s.enc)).hexdigest())
     stages.append((s.frames,s.samples-s.buf.numel(),len(ids)))
   d['pending']=len(s.buf);d['pre']=ids.copy();d['cache']=hashes;d['chunks']=stages
   ids+=s.push(w[:0],final=True);assert s.closed and ids==s.dec['hyps'][0]
 finally:
  for h in hooks:h.remove()
 d['ids']=ids
 return d
def dist(a,b):
 assert a.shape==b.shape,(a.shape,b.shape)
 v=(a-b).abs().reshape(len(a),-1).amax(1)
 return dict(max=float(v.max()),first_nonzero=next((i for i,x in enumerate(v.tolist()) if x>0),None),first_gt_1e_3=next((i for i,x in enumerate(v.tolist()) if x>.001),None))
def events(d):
 frame=0;j=0;ev=[]
 for log in d['logit']:
  v,k=log[0].topk(2);ev.append([frame,j,int(k[0]),float(v[0]-v[1])])
  if int(k[0])==0 or j==4:frame+=1;j=0
  else:j+=1
 assert [x[2] for x in ev if x[2]]==d['ids']
 return ev
def greedy(e):
 return m._greedy_frames(e,torch.tensor([e.size(1)]),m.init_decoder_state(1,e.device),5)['hyps'][0]
rr=[];alltrace=[]
with torch.inference_mode():
 for row in targets:
  ds=PackedAudio(Path('D:/STT-60db-data/packed'),'v1_val' if row['lang']=='hi' else 'v1_cv27_india_dev')
  ix=next(i for i,r in enumerate(ds.items) if r['id']==row['id'])
  w=torch.tensor(ds.wav(ix));o=cap(w,0);s=cap(w,5120);alt=cap(w,997)
  assert tok.decode(o['ids'])==row['offline'] and tok.decode(s['ids'])==row['stream']
  assert alt['ids']==s['ids'] and alt['cache']==s['cache']
  a=torch.cat(o['enc'],1);b=torch.cat(s['enc'],1);N=a.shape[1];assert N==b.shape[1]==row['frames']
  f=o['feat'][0][0];v=o['cmvn'][0][0,0];F=len(f);L=(F-7)//2;tail=L%16;split=N-(tail+1)//2
  assert tail
  def compare(k,t):
   diffs=[]
   for j,x in enumerate(s[k]):
    z=x[0] if k=='feat' else x[0,0];n=min(len(z),len(t)-32*j)
    diffs.append((t[32*j:32*j+n]-z[:n]).abs().amax(1))
   err=torch.zeros(len(t))
   for j,v in enumerate(diffs):err[32*j:32*j+len(v)]=torch.maximum(err[32*j:32*j+len(v)],v)
   return dist(err,torch.zeros_like(err))
  raw=o['raw'][0][-1,:,:tail];raw2=s['raw'][-1][0]
  assert raw.shape==raw2.shape
  ca=o['causal'][0][0,:,-tail:];cb=s['causal'][-1][0]
  ao=o['scaleout'][0][-tail:,0].T;bo=s['scaleout'][-1][:,0].T
  sa=dw._get_chunk_scale(16)[:,:tail];sb=dw._get_chunk_scale(tail)
  assert torch.allclose(ao,raw*sa+ca) and torch.allclose(bo,raw2*sb+cb)
  e1,e2=events(o),events(s)
  z=next(i for i,(x,y) in enumerate(zip(e1,e2)) if x[:3]!=y[:3])
  k=next((i for i,(x,y) in enumerate(zip(o['ids'],s['ids'])) if x!=y),min(len(o['ids']),len(s['ids'])))
  swap1=greedy(torch.cat((a[:,:split],b[:,split:]),1));swap2=greedy(torch.cat((b[:,:split],a[:,split:]),1))
  assert greedy(a)==o['ids'] and greedy(b)==s['ids']
  record=dict(id=row['id'],lang=row['lang'],ref=row['ref'],offline=row['offline'],stream=row['stream'],samples=len(w),float_pcm_sha=hashlib.sha256(w.numpy().tobytes()).hexdigest(),features=F,embed=L,encoder=N,normal_chunks=len(s['cache']),pending=s['pending'],finish_feature_pad=(-(s['pending']-400))%160,last_block=tail,first_tail_step=split,feature=compare('feat',f),cmvn=compare('cmvn',v),embedding=dist(o['embed'][0][0],torch.cat(s['embed'],1)[0]),encoder_diff=dist(a[0],b[0]),prefix_max=float((a[0,:split]-b[0,:split]).abs().max()),raw_conv_max=float((raw-raw2).abs().max()),causal_max=float((ca-cb).abs().max()),scale_max=float((sa-sb).abs().max()),post_scale_max=float((ao-bo).abs().max()),residual_after_scale_term=float(((ao-bo)-raw*(sa-sb)).abs().max()),preflush_tokens=len(s['pre']),flush_tokens=len(s['ids'])-len(s['pre']),first_event_off=e1[z],first_event_stream=e2[z],first_token_diff=k,off_tokens=len(o['ids']),stream_tokens=len(s['ids']),cache_equal=True,stream_tail_gives_stream=swap1==s['ids'],offline_tail_gives_offline=swap2==o['ids'])
  print({k:v for k,v in record.items() if k not in ['ref','offline','stream']})
  rr.append({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in record.items()})
  alltrace.append(dict(**record,offline_events=e1,stream_events=e2,cache_hashes=s['cache'],chunk_endpoints=s['chunks'],encoder_max_error_by_step=(a-b).abs().amax(-1)[0].tolist()))
savecsv('discrepancy_analysis.csv',rr)
save('trace.json',dict(loader=app,records=alltrace))
