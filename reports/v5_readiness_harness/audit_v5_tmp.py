import torch,json,sys,hashlib
from pathlib import Path
from src.audio.features import LogMel
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.data.packed import *
from src.text.tokenizer import Tokenizer
from src.evaluation.evaluate import evaluate
torch.set_num_threads(2)
torch.manual_seed(42)
c=torch.load('experiments/v5/init/u036200_ctx8.ckpt',map_location='cpu',weights_only=False)
print(c.keys(),str(c['state'])[:400],c['meta']['widened_from'],c['meta']['preset'],torch.cuda.is_available())
t=Tokenizer.load(Path('tokenizers/cp_test4_v1.json'))
assert t.record()['sha256_itos']==c['tokenizer']['sha256_itos']
m=Zipformer2Transducer(80,len(t),**c['meta']['preset'])
print(m.load_state_dict(c['model']),m.param_breakdown(),m.num_params(),len(t),t.blank_id)
ds=PackedAudio('D:/STT-60db-data/packed','v1_val')
f=LogMel()
if __name__=='__main__':
 r=evaluate(m.cuda(),f.cuda(),ds,t,'cuda',120,True,'rnnt')
 print(r['per_language'],r['micro'])
 Path('reports/v5_readiness_val.json').write_text(json.dumps(r['hyps']),encoding='utf8')
