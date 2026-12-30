import json,pandas as pd,numpy as np
from pathlib import Path
from src.text.tokenizer import Tokenizer
from src.text.v5_p250 import encode
p=Path(__file__).parent
tok=Tokenizer.load('tokenizers/cp_test4_v1.json')
r=pd.read_csv(p/'replay.csv')
sel=list(map(json.loads,open(p.parent/'model2_v5_pilot250/pilot.jsonl',encoding='utf8')))
r['targets']=[len(encode(tok,d['text_norm'])) for d in sel]
r['latin']=[sum('a'<=c<='z' for c in d['text_norm']) for d in sel]
r['masked']=[d['rnnt_only'] for d in sel]
a=pd.DataFrame(map(json.loads,open(p.parent/'v5_audio.jsonl',encoding='utf8')))
r=r.merge(a[['id','silence_pct','rail_pct']],on='id')
print(r.groupby('language')[['targets','latin','masked']].sum())
print(r.groupby('language').silence_pct.median())
r.groupby(['update','language']).agg(tokens=('targets','sum'),latin=('latin','sum'),masked=('masked','sum'),duration=('seconds','sum'),quiet=('silence_pct','median')).to_csv(p/'exposure.csv',mode='x')
d=pd.read_csv(p/'paired.csv')
base=Path('D:/STT-60db-data/packed')
meta={v['id']:v for v in map(json.loads,open(base/'v1_cv27_india_dev.jsonl',encoding='utf8'))}
def quiet(key):
 m=meta[key]
 with (base/(m['pcm_set']+'.pcm')).open('rb') as fp:
  fp.seek(2*m['offset']);w=np.frombuffer(fp.read(2*m['n']),dtype='<i2').astype(float)/32768
 return 100*((w[:len(w)//160*160].reshape(-1,160)**2).mean(1)<1e-5).mean()
d['quiet']=d.id.map(quiet)
print(d.quiet.median(),d.quiet.corr(d.WER_delta),d.quiet.corr(d.CER_delta))
print(d.groupby(pd.qcut(d.quiet,4),observed=True).agg(n=('id','size'),words=('words','sum'),ed=('errors_delta','sum'),D=('D_delta','sum')))
d[['id','quiet']].to_csv(p/'quiet.csv',mode='x',index=False)
print(r[r.language=='en'].groupby('source').rail_pct.median())
print(r.groupby('language').seconds.agg(['min','max']))
print(d.groupby(d.seconds<4)[['D36200','D36450','I36200','I36450','S36200','S36450','errors36200','errors36450','C36200','C36450']].sum().T)
