from setup_eval import *
torch.set_num_threads(1)
old=read(a/'cpu_details.json')
wavs=[]
for name in ['v1_val','v1_cv27_india_dev']:
 ds=PackedAudio(Path('D:/STT-60db-data/packed'),name)
 index={d['id']:i for i,d in enumerate(ds.items)}
 for r in old:
  if r['id'] in index:wavs.append((r,torch.tensor(ds.wav(index[r['id']]))))
assert [r['id'] for r,w in wavs]==[r['id'] for r in old]
with torch.inference_mode():
 prior=[]
 for r,w in wavs:
  if not r['offline_match']:
   ids=offline(w);small=run(w,997);normal=run(w);single=V5Stream(m).push(w,final=True)
   prior.append(dict(id=r['id'],matches=ids==small==normal==single,reference_offline_unchanged=tok.decode(ids)==r['offline'],after=tok.decode(normal)))
 print([r['matches'] for r in prior])
 subset=[r for r in rows if r['exact']=='0']
 checks=[]
 for r in subset:
  w=pcm(r);ids=json.loads(r['offline_tokens'])
  checks.append(dict(id=r['id'],packet997=ids==run(w,997),single=ids==V5Stream(m).push(w,final=True)))
 print('packet tests',len(checks))
 ww=torch.cat([w for r,w in wavs])
 def long_replay(step):
  s=V5Stream(m);ids=[];peak=0;start=time.perf_counter();parts=0
  for x in ww.split(step):
   out=s.push(x);ids+=out;parts+=int(bool(out))
   assert torch.equal(s.buf,ww[s.frames//8*5120:s.samples])
   assert int(s.enc[-1])==2*s.frames
   peak=max(peak,len(s.buf))
  ids+=s.push(ww[:0],final=True)
  return ids,dict(step=step,frames=s.frames,seconds=s.samples/16000,tokens=len(ids),peak_pending=peak,partial_pushes=parts,rtf=(time.perf_counter()-start)/(s.samples/16000))
 first,x=long_replay(5120);print('first',x)
 second,y=long_replay(13031);print('second',y)
 assert x['frames']==y['frames']==5608
 save('stress.json',dict(historical=prior,packets=checks,replays=[x,y],long_tokens_equal=first==second))
check()
