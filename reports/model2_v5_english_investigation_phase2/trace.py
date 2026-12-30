from scripts.v5_p250_eval import *
from src.data.packed import collate,feature_lengths
out=Path(__file__).parent
prev=out.parent/'model2_v5_english_investigation'
audit=json.loads((prev/'audit.json').read_text())
torch.set_num_threads(2)
ds=PackedAudio(PD,'v1_cv27_india_dev')
tok=Tokenizer.load(TOKEN);view=copy.copy(tok);view.encode=lambda s:encode(tok,s)
assert sha(TOKEN)==audit[str(TOKEN.resolve())]
f=LogMel().cuda()
with torch.inference_mode():
 for u,path in [(36200,INIT),(36450,P/'kaggle/model2_v5_p250_u036450.ckpt')]:
  assert sha(path)==audit[str(path.resolve())]
  c=torch.load(path,map_location='cpu',weights_only=False)
  if u==36200:preset=c['meta']['preset']
  m=Zipformer2Transducer(80,101,**preset)
  m.load_state_dict(c['model'],strict=True);m.cuda().eval()
  hist={r['id']:r for r in json.loads((prev/f'{u}.json').read_text())}
  result={}
  for idx in duration_batches(ds,90,shuffle=False):
   wav,wl,_,_,items=collate(ds,idx,view)
   fl=feature_lengths(wl)
   enc,lens=m.encode(f(wav.cuda()),fl.cuda());lens=lens.cuda()
   st=m.init_decoder_state(len(idx),enc.device)
   ep=m.joiner.encoder_proj(enc)
   events=[[] for i in idx]
   for t in range(enc.size(1)):
    active=t<lens
    for j in range(5):
     k=m.joiner.output_linear(torch.tanh(ep[:,t]+st['dproj'])).argmax(-1)
     for i in active.nonzero().flatten().tolist():events[i].append([t,int(k[i])])
     emit=active & (k!=0)
     if not bool(emit.any()):break
     ctx=torch.cat([st['ctx'][:,1:],k[:,None]],dim=1)
     st['ctx']=torch.where(emit[:,None],ctx,st['ctx'])
     st['dproj']=torch.where(emit[:,None],m._dec_step(st['ctx']),st['dproj'])
     active=emit
   for i,it in enumerate(items):
    key=it['id'];h=hist[key]
    assert tok.decode([k for t,k in events[i] if k])==h['hyp'] and it['text']==h['ref'] and int(wl[i])==it['n']
    result[key]=dict(frames=int(fl[i]),encoder=int(lens[i]),events=events[i],ref_tokens=view.encode(it['text']))
  assert len(result)==400
  with (out/f'trace{u}.json').open('x') as fp:json.dump(result,fp)
  print(u,'verified')
