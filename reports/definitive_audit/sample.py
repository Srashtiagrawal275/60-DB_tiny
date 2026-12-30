from pathlib import Path
import json,csv,collections,random,hashlib,wave
p=Path(__file__).resolve().parent
base=Path('hf_access_test')
def read(f):
 with open(f,encoding='utf8') as h:yield from map(json.loads,h)
def save(name,rows):
 with (p/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
human={v['id'] for v in json.loads((Path.home()/'Downloads/speech-ratings-short-12.json').read_text(encoding='utf8')).values()}
comparisons=base/'whisper_all/v2_audit/comparisons.jsonl'
def stratum(z):
 if z['category'] in ['strict','close_ctc']:return 'selected'
 if not z['whisper_edits']:return 'exact_unselected'
 if z['category']=='script_review':return 'script_review'
 return 'other'
rng=random.Random(23122026)
cells=collections.defaultdict(list)
for r,z in zip(read(base/'finetune_v1/full.jsonl'),read(comparisons),strict=True):
 assert r['id']==z['id']
 if r['id'] in human:continue
 key=(r['language'],r['source'],'short' if r['n']<64000 else 'medium' if r['n']<128000 else 'long',stratum(z))
 cells[key].append((r['group'],rng.random(),r['id']))
picks={}
for lang in ['en','hi','hi-en']:
 keys=sorted(k for k in cells if k[0]==lang)
 cap=sum(len(cells[k])-1 for k in keys)
 quotas={k:(300-len(keys))*(len(cells[k])-1)/cap for k in keys}
 alloc={k:1+int(quotas[k]) for k in keys}
 for k in sorted(keys,key=lambda k:-(quotas[k]%1))[:300-sum(alloc.values())]:alloc[k]+=1
 for k in keys:
  a=sorted(cells[k]);N=len(a);n=alloc[k];start=rng.random()
  assert 1<=n<=N
  for j in range(n):
   rid=a[int((j+start)*N/n)][2];picks[rid]=('|'.join(k),N,n)
assert len(picks)==900
order=list(picks);rng.shuffle(order)
audio=p/'audio';audio.mkdir(exist_ok=True)
records={}
for r,z in zip(read(base/'finetune_v1/full.jsonl'),read(comparisons),strict=True):
 rid=r['id']
 if rid not in picks:continue
 st,N,n=picks[rid];path='audio/%04d.wav'%(order.index(rid)+1)
 with open(r['pcm_set']+'.pcm','rb') as f:
  f.seek(2*r['offset']);x=f.read(2*r['n']);assert len(x)==2*r['n']
 with wave.open(str(p/path),'wb') as w:
  w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(x)
 records[rid]=dict(recording_id=rid,source=r['source'],language=r['language'],duration=r['n']/16000,original_transcript=r['raw_text'],whisper_transcript=z['whisper'],discrepancy_category=z['category'],audio_quality='',transcript_correctness='',missing_words='',extra_words='',script_equivalence='',reviewer_decision='pending',reviewer_notes='',training_transcript=r['text_norm'],pre_normalization=r['text_orig'],group_id=r['group'],audio_path=path,stratum=st,stratum_N=N,stratum_n=n,weight=N/n,pcm_sha256=hashlib.sha256(x).hexdigest())
rows=[records[i] for i in order]
save('human_review_sample.csv',rows)
save('blind_review.csv',[dict(audio_path=r['audio_path'],independent_transcript='',audio_quality='',unintelligible='',reviewer='',reviewer_decision='pending',notes='') for r in rows])
print(collections.Counter((r['language'],r['stratum'].split('|')[-1]) for r in rows))


