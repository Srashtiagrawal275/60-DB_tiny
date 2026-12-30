from pathlib import Path
import json,hashlib,collections,base64,io,wave
P=Path(__file__).resolve().parent
root=Path('hf_access_test')
plan=json.loads((root/'whisper_all/inputs/plan.bin').read_bytes())
d=lambda x:hashlib.blake2b(x,digest_size=16).hexdigest()
pack=json.loads((root/'Review12.html').read_text(encoding='utf8').split('const data=')[1].split(', key=')[0])
human={r['id']:r for r in pack}
g=collections.defaultdict(list)
for r in map(json.loads,(root/'finetune_v1/full.jsonl').open(encoding='utf8')):
 g[r['pcm_set']].append((r['offset'],r['id'],r['n'],r['language']))
report={}
for name,rows in sorted(g.items()):
 with open(name+'.pcm','rb') as f:
  for off,rid,n,lang in sorted(rows):
   f.seek(off*2);x=f.read(2*n)
   assert len(x)==2*n and plan.pop(d(rid.encode()))==[d(x),lang,n],rid
   if rid in human:
    with wave.open(io.BytesIO(base64.b64decode(human.pop(rid)['audio']))) as w:
     assert w.getframerate()==16000 and w.getnframes()==n and w.readframes(n)==x
 report[name]=len(rows);print(name,len(rows),flush=True)
assert not plan and not human
(P/'pcm_verification.json').write_text(json.dumps(report,indent=2))

