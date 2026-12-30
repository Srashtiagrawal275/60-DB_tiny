import json,re,collections
from pathlib import Path
import pyarrow.parquet as pq
p=Path('hf_access_test/nptel_check')
def read(f):
 with open(f,encoding='utf8') as h: yield from map(json.loads,h)
pool={r['id']:r for r in read('hf_access_test/finetune_v1/full.jsonl') if r['source']=='en_nptel'}
target={r['id']:r['clip'] for r in json.loads(Path('hf_access_test/review12_holds.json').read_text()) if r['source']=='en_nptel'}
ctc={}
for path in ['experiments/v5/label_scan/scan.jsonl','experiments/v5/nptel/select_rows_v2.jsonl','experiments/v5/nptel/select_rows.jsonl']:
 for r in read(path):
  if r['id'] in pool and r.get('hyp'):ctc.setdefault(r['id'],r['hyp'])
def words(s):return re.findall("[a-z0-9']+",(s or '').lower())
def edge(a,b):
 if a[:3]==b[:3]:return 0
 for j in range(1,min(5,len(a)-2)):
  if a[j:j+3]==b[:3]:return j
 return 0
def cross(a,b):
 return max([0]+[j for j in range(2,min(len(a),len(b),10)+1) if a[-j:]==b[:j]])
def scan(t,h):
 a,b=words(t),words(h)
 return [edge(a,b),edge(a[::-1],b[::-1]),edge(b,a),edge(b[::-1],a[::-1])]
def audit():
 out={}
 for f in Path('D:/STT-60db-data/raw/en_nptel/En-Indic').glob('*.parquet'):
  groups=collections.defaultdict(list)
  for i,r in enumerate(pq.read_table(f,columns=['video_id','start_time','duration','alignment_score','text','pred_text']).to_pylist()):
   r['id']=f'en_nptel:En-Indic/{f.name}:{i}';groups[r['video_id']].append(r)
  for v,rs in groups.items():
   rs.sort(key=lambda r:r['start_time'])
   for i,r in enumerate(rs):
    k=r['id']
    if k not in pool:continue
    d=pool[k];t=d['text_norm'];h=ctc.get(k,'')
    prev=rs[i-1] if i else None;nxt=rs[i+1] if i+1<len(rs) else None
    gap=round(nxt['start_time']-r['start_time']-r['duration'],3) if nxt else None
    e=scan(t,h)
    z=dict(video=v,course=d['group'],sec=d['n']/16000,score=r['alignment_score'],duration_diff=round(d['n']/16000-r['duration'],4),text_same=words(d['raw_text'])==words(r['text']),ctc=h,ref=t,edges=e,src_edges=scan(t,r['pred_text']),gap=gap,spill=cross(words(h),words(nxt['text'])) if nxt else 0)
    out[k]=z
    if k in target:
     print(target[k],r['start_time'],z)
     print('prev',prev['text'][-70:] if prev else '', 'next',nxt['text'][:90] if nxt else '', 'pred',r['pred_text'])
 assert out.keys()==pool.keys(),(len(out),len(pool))
 (p/'source.json').write_text(json.dumps(out))
 print(len(out),len(ctc))
if __name__=='__main__':audit()
