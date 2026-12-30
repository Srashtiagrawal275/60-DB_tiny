from pathlib import Path
import os,sys,csv,wave,json,hashlib
p=Path(__file__).resolve().parent
model=Path('hf_access_test/definitive')
sys.path.insert(0,str((model/'deps').resolve()))
os.environ['HF_HUB_OFFLINE']='1'
import torch,numpy as np
from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
torch.set_num_threads(2)
meta=json.loads((model/'meta.json').read_bytes())
assert meta['sha']=='3020b7d543a987afd986f1a5a241d47c588fe865'
with (model/'model.safetensors').open('rb') as f:
 assert hashlib.sha256(f.read()).hexdigest()==next(r['lfs']['sha256'] for r in meta['siblings'] if r['rfilename']=='model.safetensors')
processor=Wav2Vec2Processor.from_pretrained(str(model),local_files_only=True)
net,info=Wav2Vec2ForCTC.from_pretrained(str(model),local_files_only=True,use_safetensors=True,output_loading_info=True)
assert not info['missing_keys'] and not info['mismatched_keys'],info
net=net.eval().cuda()
data=[r for r in csv.DictReader((p/'human_review_sample.csv').open(encoding='utf-8-sig')) if r['language']=='hi']
assert len(data)==300
with (p/'hindi_predictions.jsonl').open('w',encoding='utf8') as f,torch.inference_mode():
 for i,r in enumerate(data):
  with wave.open(str(p/r['audio_path'])) as w:b=w.readframes(w.getnframes())
  assert hashlib.sha256(b).hexdigest()==r['pcm_sha256']
  x=np.frombuffer(b,dtype='<i2').astype(np.float32)/32768
  a=processor(x,sampling_rate=16000,return_tensors='pt')
  ids=net(**{k:v.cuda() for k,v in a.items()}).logits.argmax(-1).cpu()
  print(json.dumps(dict(id=r['recording_id'],prediction=processor.batch_decode(ids)[0]),ensure_ascii=False),file=f,flush=True)
  if i%100==99:print(i+1,flush=True)

