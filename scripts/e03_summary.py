import json,numpy as np,collections
from pathlib import Path
p=Path('reports/E03')
pairs=json.loads((p/'pairs.json').read_text(encoding='utf8'))
for c in ['original','speech']:
 for k in ['whole','local']:
  r=[x for x in pairs if x['c']==c and x['kind']==k]
  for name,a in [('all',r),('equal',[x for x in r if not x['delta_tokens']])]+[(lang,[x for x in r if x['lang']==lang]) for lang in ['en','hi','hi-en']]:
   b=[x for x in a if x[c+'_ctc']!=None]
   print(c,k,name,len(a),'ref wins',sum(x[c]<0 for x in a),'ctc',len(b),sum(x[c+'_ctc']<0 for x in b),'both wrong',sum(x[c]>0 and x[c+'_ctc']>0 for x in b))
  if k=='local':
   print('script changes',sum(x['script_change'] for x in r),'examples',collections.Counter((x['target'],x['wrong']) for x in r).most_common(4))
r=[x for x in pairs if x.get('correct_original') and x['c']=='speech']
for a in [r,[x for x in r if x['delta_tokens']==0]]:
 print('transition',len(a),collections.Counter((x['original']<0,x['speech']<0) for x in a),'median',np.median([x['original'] for x in a]),np.median([x['speech'] for x in a]))
