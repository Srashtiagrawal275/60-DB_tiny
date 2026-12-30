"""Create a separate strict agreement manifest and categorized discrepancy lists. No relabeling."""
from pathlib import Path
import hashlib,json,sys,unicodedata as ud,re,collections,math,contextlib
from rapidfuzz.distance import Levenshtein as L
root=Path('hf_access_test/whisper_all')
def digest(b):return hashlib.blake2b(b,digest_size=16).hexdigest()
def lines(path):
 with open(path,encoding='utf8') as fp:yield from map(json.loads,fp)
def tokens(s):
 return ''.join(c if ud.category(c)[0] in 'LMN' else ' ' if c not in "'’" else '' for c in ud.normalize('NFC',s).lower()).split()
def script(s):
 return (bool(re.search('[a-z]',s)),bool(re.search('[\u0900-\u097f]',s)))
def edits(ref,h):
 return [(op,i,ref[i] if op!='insert' else '',h[j] if op!='delete' else '') for op,i,j in L.editops(ref,h)]
def compare(r,h,c,blocked,prob,length):
 ref=tokens(r['text_norm']);w=tokens(h);a=tokens(c)
 we,ce=edits(ref,w),edits(ref,a)
 shared=sorted(set(we)&set(ce))
 switch=script(' '.join(ref))!=script(' '.join(w)) or any(op=='replace' and script(x)!=script(y) for op,i,x,y in we)
 uncertain=prob>=0.6 or length>=219 or not w or not a or not ref
 if r['id'] in blocked:tag='human_hold'
 elif uncertain:tag='uncertain'
 elif not we and not ce:tag='strict'
 elif switch:tag='script_review'
 elif shared:tag='shared_disagreement'
 elif not we and L.normalized_distance(' '.join(ref),' '.join(a))<=0.20:tag='close_ctc'
 elif not we:tag='whisper_only_match'
 elif not ce:tag='ctc_only_match'
 else:tag='other_disagreement'
 return tag,dict(whisper_edits=we,ctc_edits=ce,shared=shared,script_difference=switch,uncertain=uncertain)
def run(version):
 raw=root/version
 logs=''.join(f.read_text(encoding='utf8') for f in raw.glob('*.log'))
 assert 'WHISPER_VERIFIED 176975' in logs
 plan=json.loads((root/'inputs/plan.bin').read_bytes())
 wh={}
 for j in range(57):
  f=raw/f'part{j:02}.jsonl'
  sha=hashlib.sha256(f.read_bytes()).hexdigest()
  assert re.search(r'VERIFIED_PART\s+'+str(j)+r'\s+\d+\s+'+sha,logs),j
  for k,h,score,prob,n in lines(f):
   assert k not in wh and math.isfinite(score) and 0<=prob<=1
   wh[k]=(h,score,prob,n)
 assert wh.keys()==plan.keys() and len(wh)==176975
 ctc={r['id']:r['hyp'] for r in lines('experiments/v5/label_scan/scan.jsonl')}
 blocked={r['id'] for r in json.loads(Path('hf_access_test/review12_holds.json').read_text())}
 base=Path('hf_access_test/finetune_v1/full.jsonl')
 assert hashlib.sha256(base.read_bytes()).hexdigest()=='039291019807ad50e18a68ff9cabd00758e6f63a40c96c23634a252a433144d9'
 dest=root/(version+'_audit');dest.mkdir(exist_ok=True)
 stats=collections.defaultdict(collections.Counter)
 with contextlib.ExitStack() as stack:
  files={}
  def write(name,row):
   if name not in files:files[name]=stack.enter_context((dest/(name+'.jsonl')).open('w',encoding='utf8'))
   print(json.dumps(row,ensure_ascii=False),file=files[name])
  for r in lines(base):
   rid=r['id'];k=digest(rid.encode())
   assert plan[k][1:]==[r['language'],r['n']]
   h,score,prob,n=wh.pop(k)
   c=ctc[rid]
   tag,e=compare(r,h,c,blocked,prob,n)
   if tag=='strict':write('strict',r)
   if tag in ('strict','close_ctc'):write('candidate',r)
   else:write('review',dict(id=rid,category=tag))
   write('comparisons',dict(id=rid,ref=r['text_norm'],whisper=h,ctc=c,category=tag,score=score,no_speech=prob,**e))
   for key in ['all',r['language'],r['language']+'/'+r['source']]:
    d=stats[key];d['clips']+=1;d[tag]+=1;d[tag+'_samples']+=r['n']
    for op,i,x,y in e['whisper_edits']:d['whisper_'+op]+=1
    for op,i,x,y in e['shared']:d['shared_'+op]+=1
    d['whisper_exact']+=int(not e['whisper_edits']);d['ctc_exact']+=int(not e['ctc_edits'])
 assert not wh and stats['all']['human_hold']==7
 for d in stats.values():
  for k in list(d):
   if k.endswith('_samples'):d[k[:-8]+'_hours']=round(d.pop(k)/57600000,4)
 report=dict(version=version,counts=stats)
 Path('reports/phase1/whisper_all.json').write_text(json.dumps(report,indent=2))
 print(stats['all'])
if __name__=='__main__':run(sys.argv[1])
