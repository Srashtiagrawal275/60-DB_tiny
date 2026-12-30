from pathlib import Path
import json,hashlib,time,torch,numpy as np,csv
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.streaming.v5_r1 import V5Stream
from src.audio.features import LogMel
from src.data.packed import PackedAudio
from src.text.tokenizer import Tokenizer
from src.evaluation.metrics import edit_distance
p=Path(__file__).parent
q=p.parent/'model2_v5_averaged_qualification'
def read(x):return json.loads(x.read_text(encoding='utf8'))
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def save(n,s):
 with (p/n).open('x',encoding='utf8') as f:json.dump(s,f,indent=2,ensure_ascii=False)
audit=read(q/'checkpoint_integrity.json')
def check():
 for v in audit['sources']+[dict(path=audit['checkpoint'],sha256=audit['sha256'])]:assert sha(v['path'])==v['sha256']
 assert sha('tokenizers/cp_test4_v1.json')==audit['tokenizer_sha256']
check()
torch.set_num_threads(2);torch.manual_seed(36200)
c=torch.load(audit['checkpoint'],map_location='cpu',weights_only=True)
assert c['meta']['preset']==audit['preset']
m=Zipformer2Transducer(80,101,**audit['preset']);m.load_state_dict(c['model'],strict=True);m.eval()
assert m.context_size==8 and m.stream_chunk_frames()==(45,32) and m.left_context_frames==128
tok=Tokenizer.load('tokenizers/cp_test4_v1.json')
front=LogMel();clock=time.perf_counter
def offline(w):
 f=front(w[None]);l=torch.tensor([f.shape[1]])
 return m.greedy_rnnt(f,l)[0]
def savecsv(name,rr):
 with (p/name).open('x',encoding='utf-8-sig',newline='') as fp:
  writer=csv.DictWriter(fp,fieldnames=rr[0]);writer.writeheader();writer.writerows(rr)
