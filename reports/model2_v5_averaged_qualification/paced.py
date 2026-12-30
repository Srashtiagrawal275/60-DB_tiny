from pathlib import Path
p=Path(__file__).parent
exec((p/'stream_bench.py').read_text(encoding='utf-8-sig').split('with torch.inference_mode():')[0])
trials=json.load(open(p/'new_greedy.json'))['trials']
data=np.load(p/'dev_audio.npz')
wave=lambda k:torch.tensor(data[k].astype(np.float32)/32768.)
res=[];inter=[]
with torch.inference_mode():
 run(samples[1][1])
 for j in [1,5,13,17,25,29]:
  item=trials[j];w=wave(item['id']);sec=len(w)/16000
  start=clock();stream=V5Stream(m);first=None;ids=[]
  for pos in range(0,len(w),5120):
   v=w[pos:pos+5120];due=(pos+len(v))/16000
   time.sleep(max(0,start+due-clock()))
   ids+=stream.push(v)
   if ids and first is None:first=clock()-start
  u=clock();ids+=stream.push(w[:0],final=True);finish=clock()
  res.append(dict(id=item['id'],seconds=sec,first=first,final=finish-start,tail_ms=1000*(finish-start-sec),flush_ms=1000*(finish-u),match=tok.decode(ids)==item['offline']))
 for j in [0,2,4]:
  pair=[trials[j],trials[12+j],trials[24+j]]
  ss=[V5Stream(m) for v in pair];ws=[wave(v['id']) for v in pair];outs=[[] for v in pair]
  for a in range(0,max(map(len,ws)),3079):
   for idx,w in enumerate(ws):
    if a<len(w):outs[idx]+=ss[idx].push(w[a:a+3079],final=a+3079>=len(w))
  inter.extend(tok.decode(o)==v['offline'] for o,v in zip(outs,pair))
 save('paced.json',dict(rows=res,interleaved=inter))
 print('paced',len(res),sum(r['match'] for r in res),np.median([r['first'] for r in res]),np.median([r['tail_ms'] for r in res]),sum(inter))
