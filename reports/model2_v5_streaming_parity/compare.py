from setup_eval import *
frames=[];scored=[]
def test(r):
 w=pcm(r);ref=r['reference'];f=front(w[None]);l=torch.tensor([f.shape[1]])
 enc,N=m.encode(f,l)
 off=m._greedy_frames(enc,N,m.init_decoder_state(1,'cpu'),5)['hyps'][0]
 assert tok.decode(off)==r['offline'] and off==json.loads(r['offline_tokens'])
 s=V5Stream(m);chunks=[];emb=[];features=[];scaled=[]
 def tap(module,inputs,output):chunks.append(inputs[0].clone())
 def mel(module,inputs,output):features.append(output.clone())
 def norm(module,inputs,output):scaled.append(inputs[0][:,0].clone())
 def get_emb(module,inputs,output):emb.append(output.clone())
 hooks=[m.joiner.encoder_proj.register_forward_hook(tap),s.front.register_forward_hook(mel),m.encoder_embed.conv.register_forward_hook(norm),m.encoder_embed.out_norm.register_forward_hook(get_emb)]
 ids=[];start=time.perf_counter()
 try:
  for v in w.split(5120):
   ids+=s.push(v)
   assert int(s.enc[-1].item())==2*s.frames
   assert torch.equal(s.buf,w[s.frames//8*5120:s.samples])
  before=len(ids);ids+=s.push(w[:0],final=True)
 finally:
  for hook in hooks:hook.remove()
 sec=time.perf_counter()-start
 assert s.frames==int(N[0])==int(r['frames']) and s.samples==len(w) and s.closed
 normed=m._norm(f);fo=m.encoder_embed(normed,l)[0]
 mf=mc=0.;coverage=set()
 for j,(ft,cm) in enumerate(zip(features,scaled,strict=True)):
  st=j*32;end=st+ft.size(1)
  assert end<=f.size(1) and (end-1)*160+400<=len(w)
  coverage.update(range(st,end))
  mf=max(mf,float((f[:,st:end]-ft).abs().max()))
  mc=max(mc,float((normed[:,st:end]-cm).abs().max()))
 assert len(coverage)==f.size(1)
 e=torch.cat(chunks,1);es=torch.cat(emb,1)
 assert e.shape==enc.shape and es.shape==fo.shape
 frames.append(dict(id=r['id'],samples=len(w),unique_frames=len(coverage),last_start_sample=(len(coverage)-1)*160,last_end_exclusive=(len(coverage)-1)*160+400,tail_samples=len(w)-((len(coverage)-1)*160+400),embedding_frames=fo.size(1),last_width=fo.size(1)%16 or 16,encoder_steps=s.frames,feature_max=mf,cmvn_max=mc,embedding_max=float((fo-es).abs().max()),encoder_max=float((enc-e).abs().max())))
 h=tok.decode(ids)
 scored.append(dict(id=r['id'],lang=r['lang'],duration=r['duration'],group=r['group'],seconds=r['seconds'],reference=ref,offline=tok.decode(off),stream_before=r['stream'],stream_after=h,offline_ids=json.dumps(off),before_ids=r['stream_tokens'],after_ids=json.dumps(ids),before_exact=int(r['exact']),after_exact=int(h==r['offline']),tokens_equal=int(ids==off),token_edits=edit_distance(off,ids),preflush=before,flush=len(ids)-before,words=r['words'],chars=r['chars'],offline_words=r['offline_word_edits'],offline_chars=r['offline_char_edits'],before_words=r['stream_word_edits'],before_chars=r['stream_char_edits'],after_words=edit_distance(ref.split(),h.split()),after_chars=edit_distance(ref.strip(),h.strip()),instrumented_seconds=sec))
with torch.inference_mode():
 for r in sorted(rows,key=lambda r:int(r['exact'])):
  test(r)
  if len(scored) in [1,18] or len(scored)%25==0:print(len(scored),sum(x['tokens_equal'] for x in scored))
  if len(scored)==18:table('retested_18.csv',scored)
table('final_comparison.csv',scored)
save('frame_comparison.json',dict(before_probe=read(p/'probe_before.json'),after=frames))
check()
