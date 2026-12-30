from pathlib import Path
import pandas as pd
from scripts.m2_cleanup_proposal import text_norm
from src.evaluation.metrics import wer,cer
p=Path(__file__).parent
a=pd.read_csv(p/'paired_scores.csv',keep_default_na=False)
a=a[a.source.str.startswith('vaani')]
obj=[]
for k,g in list(a.groupby(['lang','duration']))+[((l,'all'),s) for l,s in a.groupby('lang')]:
 for m in ['baseline','average']:
  r=dict(lang=k[0],duration=k[1],n=len(g),model=m,hours=g.seconds.sum()/3600,speakers=g.speaker.nunique())
  for j in ['words','chars','S','D','I','C','edits','empty']:r[j]=g[m+'_'+j].sum()
  r['WER']=100*r['edits']/r['words'];r['CER']=100*r['C']/r['chars']
  if k[1]=='all':
   r['norm_WER']=100*wer(g.reference.map(text_norm),g[m]);r['norm_CER']=100*cer(g.reference.map(text_norm),g[m])
  obj.append(r)
z=pd.DataFrame(obj);print(z[['lang','duration','model','n','WER','CER','norm_WER','norm_CER']].tail(6).round(3))
z.to_csv(p/'primary_breakdown.csv',index=False,mode='x')
