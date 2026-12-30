from common_eval import *
exec((p/'isolate.py').read_text(encoding='utf-8-sig').split('out=[];\n')[0].split('\nout=[]\nwith torch')[0])
audio=np.load(q/'dev_audio.npz')
out=[]
with torch.inference_mode():
 for r in csv.DictReader(open(p/'offline_streaming_comparison.csv',encoding='utf-8-sig')):
  if r['exact']=='1':continue
  w=torch.tensor(audio[r['id']].astype(np.float32)/32768)
  emb=[];hook=obs(m.encoder_embed.out_norm,emb)
  s=V5Stream(m);s.push(w);before=len(s.dec['hyps'][0]);s.push(w[:0],final=True)
  hook.remove();xs=torch.cat(emb,1)
  f=front(w[None]);xo=m.encoder_embed(m._norm(f),torch.tensor([f.size(1)]))[0]
  assert xo.shape==xs.shape
  def label(seq):
   if seq==json.loads(r['offline_tokens']):return 'offline'
   if seq==json.loads(r['stream_tokens']):return 'stream'
   return 'third'
  assert label(dec(off(xo)))=='offline' and label(dec(stream(xs)))=='stream'
  a=label(dec(stream(xo)));b=label(dec(off(xs)))
  out.append(dict(id=r['id'],lang=r['lang'],nominal_remainder=xo.shape[1]%16,embedding_max_gap=arraydiff(xs,xo),encoder_path_alone=a,embedding_path_alone=b,preflush_tokens=before,first_diff=int(r['first_different_index'])))
  print(len(out),a,b)
savecsv('crossed_paths.csv',out)
