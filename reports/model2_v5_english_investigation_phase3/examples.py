import pandas as pd,json
from pathlib import Path
p=Path(__file__).parent
a=pd.read_csv(p/'acoustic_inspection.csv',keep_default_na=False)
d=pd.read_csv(p/'panel.csv').set_index('id')
a['priority']=(a.D_delta>0).astype(int)
a['hash']=a.id.map(d.order)
def pick(g,n):
 g=g.sort_values(['priority','hash'],ascending=[False,True]);seen=set();ids=[]
 for i,r in g.iterrows():
  if r.speaker not in seen:ids.append(i);seen.add(r.speaker)
 return (ids+[i for i in g.index if i not in ids])[:n]
def sample(f,r):
 print('### ['+r.id+']('+Path(r.audio).as_uri()+')',file=f)
 print(f'\n{r.seconds:.3f} s · {r.category} · {r.activity} · energy-active {r.ratio:.1%} · Δ word edits {r.errors_delta:+d} · Δ deletions {r.D_delta:+d}\n',file=f)
 for label,k in [('Reference','ref'),('36,200','baseline'),('36,450','pilot'),('New deletion positions','new_deletions'),('New exact spelling join','new_exact_join'),('Lost spaces [after word, baseline encoder step, pilot edit]','lost_space_after_word_baseline_frame_op')]:
  print('- '+label+' — '+(r[k] or 'none'),file=f)
 print('\n'+r.evidence+'. Audibility unverified. Internal low-energy intervals in 10 ms units '+r.pauses+'.\n',file=f)
with open(p/'representative_examples.md','x',encoding='utf8') as f:
 print('# Listening guide\n\nAll 400 pairs received waveform and trace inspection. These examples prioritize increased deletions within each category, then hash order, taking distinct speakers before repeats. Word positions start at one. Encoder steps start at zero. Neither edit location nor audio energy confirms what was spoken. Local audio links require the original drive.\n',file=f)
 for short in [True,False]:
  for cat,n in [('regressed',20),('improved',10),('unchanged',10)]:
   g=a.loc[pick(a[(a.short==short)&(a.category==cat)],n if short else 5)]
   print('##',('<4 s' if short else '≥4 s'),cat,len(g),'clips from',g.speaker.nunique(),'speakers\n',file=f)
   for _,r in g.iterrows():sample(f,r)
 print('## Complete listening queue\n\nReview all flagged clips below. For an unbiased check, listen without predictions first, mark the word audible, absent, unclear or reference mismatch and timestamp the disputed span. Then inspect both hypotheses in randomized order. Resolve disagreements with a second listener.\n',file=f)
 for _,r in a[a.listen].sort_values(['priority','hash'],ascending=[False,True]).iterrows():sample(f,r)
a[a.listen][['id','audio','ref','baseline','pilot','new_deletions','lost_space_after_word_baseline_frame_op','evidence']].to_csv(p/'listen.csv',mode='x',index=False)
