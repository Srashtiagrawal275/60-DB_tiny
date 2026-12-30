from pathlib import Path
import torch,time,json,hashlib,ctypes,random,numpy as np
from src.streaming.v5_r1 import V5Stream
from src.audio.features import LogMel
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.text.tokenizer import Tokenizer
from src.data.packed import PackedAudio
from src.decoding.rnnt_beam import modified_beam_search
from src.evaluation.metrics import edit_distance
p=Path(__file__).parent
def save(n,v):
 with (p/n).open('x') as f:json.dump(v,f,indent=2)
def mem():
 class Counters(ctypes.Structure):
  _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(f'm{i}',ctypes.c_size_t) for i in range(8)]
 c=Counters();c.cb=ctypes.sizeof(c)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),c.cb)
 return round(c.m0/1048576,2)
torch.set_num_threads(2);torch.manual_seed(36200)
ck=next(p.glob('*.ckpt'))
c=torch.load(ck,map_location='cpu',weights_only=True)
m=Zipformer2Transducer(80,101,**c['meta']['preset']);m.load_state_dict(c['model'],strict=True);m.eval()
assert m.stream_chunk_frames()==(45,32) and m.left_context_frames==128 and m.chunk_size==16
tok=Tokenizer.load('tokenizers/cp_test4_v1.json')
samples=[]
for name,lang in [('v1_val','hi'),('v1_val','hi-en'),('v1_cv27_india_dev','en')]:
 ds=PackedAudio(Path('D:/STT-60db-data/packed'),name)
 ix=sorted([i for i,v in enumerate(ds.items) if v['language']==lang],key=lambda i:ds.items[i]['n'])
 for j in np.linspace(0,len(ix)-1,12).round().astype(int):
  i=ix[j];samples.append((ds.items[i],torch.tensor(ds.wav(i))))
clock=time.perf_counter
def sync():
 if next(m.parameters()).is_cuda:torch.cuda.synchronize()
def run(w,step=5120,timed=False,check=False):
 sync();t=clock();s=V5Stream(m);ids=[];first=None;nonempty=0;costs=[];available=0;lag=0;peak=0
 for pos in range(0,len(w),step):
  v=w[pos:pos+step];arrival=(pos+len(v))/16000
  old=s.frames
  u=clock();new=s.push(v)
  if timed:sync()
  dt=clock()-u;costs.append(dt);available=max(available,arrival)+dt
  ids+=new
  if new:
   nonempty+=1
   if first is None:first=available
  if check:
   assert s.samples==pos+len(v) and s.frames%8==0 and int(s.enc[-1][0])==s.frames*2
   assert torch.equal(s.buf.cpu(),w[s.frames//8*5120:s.samples])
  peak=max(peak,s.buf.numel())
 u=clock();ids+=s.push(w[:0],final=True);sync();flush=clock()-u
 total=clock()-t;sec=len(w)/16000
 assert s.samples==len(w) and s.closed and s.buf.numel()==0 and ids==s.dec['hyps'][0]
 assert s.frames==max(0,(((max(0,(len(w)-400)//160+1)-7)//2+1)//2))
 try:s.push(w[:0]);raise AssertionError
 except RuntimeError:pass
 return ids,dict(seconds=sec,frames=s.frames,partial_pushes=nonempty,first_partial_s=first,total_compute_s=total,final_flush_ms=flush*1000,arrival_to_final_s=available+flush,after_audio_ms=(available+flush-sec)*1000,push_ms_p95=1000*float(np.percentile(costs,95)) if costs else 0,max_buffer_samples=peak,rtf=total/sec if sec else None)
def summarize(data):
 total=sum(x['total_compute_s'] for x in data);secs=sum(x['seconds'] for x in data)
 o=dict(n=len(data),seconds=secs,rtf=total/secs,throughput=secs/total,process_peak_working_set_MiB=mem(),with_partial=sum(x['first_partial_s'] is not None for x in data))
 for k in ['first_partial_s','final_flush_ms','arrival_to_final_s','after_audio_ms','total_compute_s','push_ms_p95']:
  v=[x[k] for x in data if x[k]!=None]
  o[k]=dict(zip(['median','p95'],np.percentile(v,[50,95]).tolist()))
 return o
with torch.inference_mode():
 front=LogMel()
 probes=[0,1,399,400,1599,1679,1680,1681,1999,2000,7439,7440,7441,12559,12560,12561,15377]
 for n in probes:
  w=torch.randn(n)*.01
  assert run(w,997,check=True)[0]==run(w,max(1,n))[0]
 print('boundary pass')
 run(samples[1][1])
 cpu=[];base=[];bench=[]
 for j,(item,w) in enumerate(samples):
  ids,r=run(w,timed=True);base.append(ids)
  ids2,_=run(w,997,check=True)
  x=front(w[None]);l=torch.tensor([x.size(1)])
  u=clock();enc,T=m.encode(x,l);enc_s=clock()-u
  u=clock();st=m.init_decoder_state(1,enc.device);off=m._greedy_frames(enc,T,st,5)['hyps'][0];gt=clock()-u
  u=clock();beam=modified_beam_search(m,enc[0,:int(T[0])],beam=4);bt=clock()-u
  r.update(id=item['id'],lang=item['language'],packet_match=ids==ids2,offline_match=ids==off,ref=item['text'],stream=tok.decode(ids),offline=tok.decode(off))
  cpu.append(r);bench.append(dict(id=item['id'],lang=item['language'],ref=item['text'],seconds=len(w)/16000,greedy=r['offline'],beam=tok.decode(beam),encode_s=enc_s,greedy_s=gt,beam_s=bt))
  if j%6==5:print('cpu',j+1)
 save('cpu_details.json',cpu);save('decoder_details.json',bench)
 assert run(samples[0][1])[0]==base[0]
 long=torch.cat([s[1] for s in samples])
 ids,stress=run(long,timed=True)
 stress.update(tokens=len(ids),packet_match=ids==run(long,13031,check=True)[0])
 print('stress',stress)
 gpu=[]
 m.cuda();run(samples[1][1]);torch.cuda.reset_peak_memory_stats()
 for j,(item,w) in enumerate(samples):
  ids,r=run(w,timed=True);r.update(id=item['id'],cpu_match=ids==base[j])
  gpu.append(r)
 save('gpu_details.json',gpu)
 stats=dict(chunk_ms=320,left_context_ms=2560,feature_lookahead_ms=130,first_window_samples=7440,advance_samples=5120,noise_lengths=probes,cpu_threads=2,cpu=summarize(cpu),gpu=summarize(gpu),gpu_name=torch.cuda.get_device_name(),gpu_peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576,gpu_peak_reserved_MiB=torch.cuda.max_memory_reserved()/1048576,packet_matches=sum(r['packet_match'] for r in cpu),cpu_gpu_matches=sum(r['cpu_match'] for r in gpu),offline_matches=sum(r['offline_match'] for r in cpu),long_concatenation_cpu=stress,reset_replay=True)
 save('streaming_metrics.json',stats);print(stats)
