from scripts.v5_p250_eval import *
out=Path(__file__).parent
torch.set_num_threads(2)
cfg=yaml.safe_load(CFG.read_text())
assert sha(CFG)=='34b3e48a1df3b390ae2e79c5fafcc0c9555874702df4e9e193dcef19e54368cf'
paths=[INIT,P/'kaggle/model2_v5_p250_u036450.ckpt',TOKEN,ROOT/cfg['normalization']['implementation']]
hashes=[sha(p) for p in paths]
assert hashes==[cfg['weights']['sha256'],list(rows(P/'kaggle/pilot.jsonl'))[-2]['sha256'],cfg['tokenizer']['sha256'],cfg['normalization']['sha256']]
old=baseline()[1]
name='v1_cv27_india_dev'
ds=PackedAudio(PD,name)
assert len(ds.items)==len(old)==400
tok=Tokenizer.load(TOKEN);view=copy.copy(tok);view.encode=lambda s:encode(tok,s)
models=[]
for u,p in zip([36200,36450],paths):
 c=torch.load(p,map_location='cpu',weights_only=False)
 assert c['state']['update']==u
 if u==36200:preset=c['meta']['preset']
 m=Zipformer2Transducer(80,101,**preset)
 m.load_state_dict(c['model'],strict=True)
 models.append(m.cuda().eval())
 print(u,'loaded')
f=LogMel().cuda()
audit={str(p):h for p,h in zip(paths,hashes)}
for p in [PD/(name+'.jsonl'),Path('src/evaluation/evaluate.py'),Path('src/evaluation/metrics.py'),Path('src/models/zipformer2/asr_model.py')]:audit[str(p)]=sha(p)
for u,m,archive in zip([36200,36450],models,[old,json.loads((P/(name+'_final.json')).read_text())]):
 data=evaluate(m,f,ds,view,'cuda',90,True,'rnnt')['hyps']
 assert len(data)==len(archive)==400 and all(a['id']==b['id']==d['id'] and a['ref']==b['ref']==d['ref'] for a,b,d in zip(old,archive,data))
 audit[str(u)]=sum(a['hyp']!=b['hyp'] for a,b in zip(data,archive))
 print(u,audit[str(u)])
 (out/f'{u}.json').write_text(json.dumps(data))
(out/'audit.json').write_text(json.dumps(audit,indent=2))
