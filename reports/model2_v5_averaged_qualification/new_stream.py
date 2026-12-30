from pathlib import Path
p=Path(__file__).parent
prefix=(p/'stream_bench.py').read_text(encoding='utf-8-sig').split('with torch.inference_mode():')[0]
exec(prefix)
import sys
mode=sys.argv[1]
screen=json.load(open(p/'overlap.json'))
ok=set(screen['dev_clean_ids'])
md=[v for v in map(json.loads,open('experiments/v5/v5_dev_vaani.jsonl',encoding='utf8')) if v['id'] in ok]
data=np.load(p/'dev_audio.npz')
trials=[]
for lang in ['hi','hi-en','en']:
 g=sorted([v for v in md if v['language']==lang],key=lambda v:v['n'])
 for chunk in np.array_split(g,12):
  v=min(chunk,key=lambda r:hashlib.sha256(r['id'].encode()).digest())
  trials.append((v,torch.tensor(data[v['id']].astype(np.float32)/32768)))
front=LogMel()
def decode(w):
 t=clock();x=front(w[None]);l=torch.tensor([x.shape[1]]);enc,T=m.encode(x,l);a=clock()
 if mode=='beam':ids=modified_beam_search(m,enc[0,:int(T[0])],beam=4)
 else:ids=m._greedy_frames(enc,T,m.init_decoder_state(1,enc.device),5)['hyps'][0]
 end=clock()
 return dict(offline=tok.decode(ids),decoder_ms=(end-a)*1000,total_s=end-t)
with torch.inference_mode():
 decode(trials[0][1]);res=[]
 for v,w in trials:
  r=decode(w);r.update(id=v['id'],seconds=len(w)/16000,ref=v['text'],language=v['language'],group=v['group'])
  res.append(r)
 save('new_'+mode+'.json',dict(peak_process_MiB=mem(),trials=res))
 print(mode,mem())
 if mode=='greedy':
  results=[]
  for (v,w),r in zip(trials,res):
   ids,st=run(w,timed=True)
   other=V5Stream(m);one=other.push(w,final=True)
   st.update(id=v['id'],hyp=tok.decode(ids),one_shot=ids==one,offline_match=tok.decode(ids)==r['offline'])
   results.append(st)
  save('new_stream.json',dict(stats=summarize(results),rows=results))
  print(sum(z['offline_match'] for z in results),sum(z['one_shot'] for z in results))

