from pathlib import Path
import json,hashlib,torch,csv,numpy as np,time
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.streaming.v5_r1 import V5Stream
from src.audio.features import LogMel
from src.data.packed import PackedAudio
from src.text.tokenizer import Tokenizer
from src.evaluation.metrics import edit_distance
p=Path(__file__).parent
q=p.parent/'model2_v5_streaming_qualification'
a=p.parent/'model2_v5_averaged_qualification'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(name,d):
 with (p/name).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def table(name,rr):
 with (p/name).open('x',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=rr[0]);wr.writeheader();wr.writerows(rr)
metrics=read(q/'streaming_metrics.json')
audit=read(a/'checkpoint_integrity.json')
def check():
 hashes={r['path']:r['sha256'] for r in audit['sources']}
 hashes[audit['checkpoint']]=audit['sha256']
 hashes['tokenizers/cp_test4_v1.json']=audit['tokenizer_sha256']
 for f,h in hashes.items():assert sha(f)==h
 return hashes
check();torch.set_num_threads(2);torch.manual_seed(36200)
ck=torch.load(audit['checkpoint'],map_location='cpu',weights_only=True)
m=Zipformer2Transducer(80,101,**audit['preset']);m.load_state_dict(ck['model'],strict=True);m.eval()
assert m.num_params()==audit['parameters'] and ck['meta']['preset']==audit['preset']
tok=Tokenizer.load('tokenizers/cp_test4_v1.json');front=LogMel()
data=np.load(a/'dev_audio.npz')
rows=list(csv.DictReader(open(q/'offline_streaming_comparison.csv',encoding='utf-8-sig')))
def pcm(r):return torch.tensor(data[r['id']].astype(np.float32)/32768)
def offline(w):
 f=front(w[None]);return m.greedy_rnnt(f,torch.tensor([f.size(1)]))[0]
def run(w,step=5120):
 s=V5Stream(m);ids=[]
 for v in w.split(step):ids+=s.push(v)
 ids+=s.push(w[:0],final=True)
 assert s.closed and ids==s.dec['hyps'][0] and s.samples==len(w)
 return ids
