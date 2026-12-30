from scripts.v5_p250_eval import *
import numpy as np,soundfile as sf,time
p=Path(__file__).parent
read=lambda f:json.loads((p/f).read_text(encoding='utf8'))
audit=read('checkpoint_integrity.json');overlap=read('overlap.json')
torch.set_num_threads(2)
tok=Tokenizer.load(TOKEN);view=copy.copy(tok);view.encode=lambda s:encode(tok,s)
assert sha(TOKEN)==audit['tokenizer_sha256']
class DS:
 def __len__(self):return len(self.items)
 def wav(self,i):return self.data[self.items[i]['id']].astype(np.float32)/32768.
 def seconds(self,i):return self.items[i]['n']/16000
ds=DS();ds.items=[];ds.data={}
dev=np.load(p/'dev_audio.npz')
for file,ids in [('v5_dev_vaani.jsonl',overlap['dev_clean_ids']),('cv28_india/v5_cv28_add.jsonl',overlap['cv28_clean_ids'])]:
 lookup={d['id']:d for d in rows(Path('experiments/v5')/file)}
 for k in ids:
  d=lookup[k];ds.items.append(d)
  if k.startswith('vaani:'):x=dev[k]
  else:x=sf.read(Path('D:/STT-60db-data/raw/en_cv28_india_v5/flac16k')/(k.split(':')[1][:-4]+'.flac'),dtype='int16')[0]
  assert len(x)==d['n'];ds.data[k]=x
print('panel',len(ds.items))
f=LogMel().cuda()
for name,file,h in [('baseline',INIT,audit['sources'][0]['sha256']),('average',next(p.glob('*.ckpt')),audit['sha256'])]:
 assert sha(file)==h
 c=torch.load(file,map_location='cpu',weights_only=name=='average')
 m=Zipformer2Transducer(80,101,**audit['preset']);m.load_state_dict(c['model'],strict=True);m.cuda().eval()
 start=time.perf_counter()
 with torch.inference_mode():o=evaluate(m,f,ds,view,'cuda',90,True,'rnnt')
 assert len(o['hyps'])==len(ds.items)
 print(name,time.perf_counter()-start,o['per_language'])
 with (p/(name+'_dev.json')).open('x') as fp:json.dump(o['hyps'],fp)
 del m,c
