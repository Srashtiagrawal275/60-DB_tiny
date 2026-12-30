from common_eval import *
from collections import Counter
exclude={r['id'] for r in read(q/'new_greedy.json')['trials']}
meta=[d for d in csv.DictReader(open(q/'paired_scores.csv',encoding='utf8')) if d['source'].startswith('vaani') and d['id'] not in exclude]
audio=np.load(q/'dev_audio.npz')
def bucket(r):
 s=float(r['seconds']);return 'short' if s<4 else 'medium' if s<=6 else 'long'
def key(r):return hashlib.sha256(('36200'+r['id']).encode()).hexdigest()
panel=[]
for lang in ['hi','hi-en','en']:
 counts=Counter()
 for bn,n in [('short',34),('medium',33),('long',33)]:
  pool=[r for r in meta if r['lang']==lang and bucket(r)==bn]
  for part in np.array_split(sorted(pool,key=lambda r:float(r['seconds'])),n):
   v=min(part,key=lambda r:(counts[r['speaker']],key(r)));panel.append(v);counts[v['speaker']]+=1
def test(w):
 sec=len(w)/16000
 t=clock();off=offline(w);off_s=clock()-t
 t=clock();stream=V5Stream(m);ready=clock()-t;first=None;ids=[];partial=[];slow=0
 for pos in range(0,len(w),5120):
  chunk=w[pos:pos+5120];u=clock();new=stream.push(chunk);dt=clock()-u
  ready=max(ready,(pos+len(chunk))/16000)+dt;slow+=int(dt>.320)
  ids.extend(new)
  if new:
   if first is None:first=ready
   partial.append([pos+len(chunk),len(ids)])
 before=len(ids);u=clock();ids.extend(stream.push(w[:0],final=True));end=clock()
 assert stream.closed and stream.samples==len(w) and ids==stream.dec['hyps'][0]
 assert stream.frames==max(0,(((front.num_frames(len(w))-7)//2+1)//2))
 a=tok.decode(off);b=tok.decode(ids)
 return dict(samples=len(w),seconds=sec,frames=stream.frames,offline=a,stream=b,exact=int(a==b),token_exact=int(off==ids),token_edits=edit_distance(off,ids),first_different_index=next((j for j,(l,r) in enumerate(zip(off,ids)) if l!=r),min(len(off),len(ids)) if off!=ids else -1),offline_tokens=json.dumps(off),stream_tokens=json.dumps(ids),partial_count=len(partial),tokens_on_flush=len(ids)-before,first_partial_s=first,final_flush_ms=1000*(end-u),end_to_final_ms=1000*(ready+end-u-sec),offline_s=off_s,stream_s=end-t,rtf=(end-t)/sec,over_320ms=slow)
rr=[]
with torch.inference_mode():
 test(torch.tensor(audio[panel[0]['id']].astype(np.float32)/32768))
 for i,r in enumerate(sorted(panel,key=key)):
  w=torch.tensor(audio[r['id']].astype(np.float32)/32768)
  assert abs(len(w)/16000-float(r['seconds']))<1e-7
  ref=r['reference'];row=dict(id=r['id'],lang=r['lang'],group=r['speaker'],duration=bucket(r),reference=ref,words=len(ref.split()),chars=len(ref.strip()),**test(w))
  for k in ['offline','stream']:
   row[k+'_word_edits']=edit_distance(ref.split(),row[k].split());row[k+'_char_edits']=edit_distance(ref.strip(),row[k].strip())
   row[k+'_WER']=100*row[k+'_word_edits']/row['words'];row[k+'_CER']=100*row[k+'_char_edits']/row['chars']
  rr.append(row)
  if len(rr)%25==0:print(len(rr),sum(x['exact'] for x in rr),sum(x['stream_s'] for x in rr))
savecsv('offline_streaming_comparison.csv',rr)
check()
