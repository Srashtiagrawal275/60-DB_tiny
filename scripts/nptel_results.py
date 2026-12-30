import json,re,collections
from pathlib import Path
p=Path('hf_access_test/nptel_check')
src=json.loads((p/'source.json').read_text())
diff=json.loads((p/'audio_diff.json').read_text())
panel=[json.loads(l) for l in (p/'second.jsonl').read_text().splitlines()]
assert len(set(r['id'] for r in panel))==203 and diff.keys()==src.keys()
def words(s):return re.findall("[a-z0-9']+",s.lower())
def edge(a,b):
 if a[:3]==b[:3]:return 0
 for j in range(1,min(5,len(a)-2)):
  if a[j:j+3]==b[:3]:return j
 return 0
def scan(t,h):
 a,b=words(t),words(h)
 return [edge(a,b),edge(a[::-1],b[::-1]),edge(b,a),edge(b[::-1],a[::-1])]
def same(a,b):return any(x and x==y for x,y in zip(a,b))
def stats(es):
 return dict(n=len(es),any=sum(map(any,es)),start_missing=sum(bool(e[0]) for e in es),end_missing=sum(bool(e[1]) for e in es),start_added=sum(bool(e[2]) for e in es),end_added=sum(bool(e[3]) for e in es))
d=list(src.values())
s=dict(clips=len(d),hours=sum(r['sec'] for r in d)/3600,courses=len({r['course'] for r in d}),videos=len({r['video'] for r in d}),pcm_exact=sum(v==0 for v in diff.values()),same_text=sum(r['text_same'] for r in d),duration_mismatch=sum(bool(r['duration_diff']) for r in d),next_available=sum(r['gap'] is not None for r in d),overlap=sum(r['gap'] is not None and r['gap']<0 for r in d),ctc=stats([r['edges'] for r in d]),source_pred=stats([r['src_edges'] for r in d]))
queue={}
for k,r in src.items():
 if same(r['edges'],r['src_edges']):queue[k]=['source and CTC agree on edge shift']
s['dual']=len(queue)
for k,r in src.items():
 if r['duration_diff'] or diff[k]:queue.setdefault(k,[]).append('check duration or packing')
w=[]
for r in panel:
 k=r['id'];z=src[k];e=scan(r['ref'],r['hyp'])
 if r['human']:queue.setdefault(k,[]).append('listener mismatch')
 else:
  w.append(e)
  if any(e):queue.setdefault(k,[]).append('second recognizer edge')
s['random_whisper']=stats(w)
s['random_ctc']=stats([src[r['id']]['edges'] for r in panel if not r['human']])
s['random_agree']=sum(same(e,src[r['id']]['edges']) for e,r in zip(w,[r for r in panel if not r['human']]))
s['queue']=len(queue)
s['queue_hours']=round(sum(src[k]['sec'] for k in queue)/3600,3)
(p/'review_queue.json').write_text(json.dumps(queue,indent=2))
Path('reports/phase1/nptel_alignment.json').write_text(json.dumps(s,indent=2))
print(s)
