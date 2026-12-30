from audit_v5_tmp import *
from src.evaluation.metrics import cer,wer
from scripts.m2_cleanup_proposal import text_norm
ds=PackedAudio('D:/STT-60db-data/packed','v1_cv27_india_dev')
r=evaluate(m.cuda(),f.cuda(),ds,t,'cuda',90,True,'rnnt')['hyps']
Path('reports/v5_readiness_india.json').write_text(json.dumps(r))
for a in [r,r+[d for d in json.load(open('reports/v5_readiness_val.json')) if d['lang']!='en']]:
 for norm in [False,True]:
  x,y=[[text_norm(d[k]) if norm else d[k] for d in a] for k in ('ref','hyp')]
  print(len(a),norm,cer(x,y),wer(x,y))
