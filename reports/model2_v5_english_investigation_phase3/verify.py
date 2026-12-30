import csv,json,hashlib,sys,re
from pathlib import Path
from collections import Counter
p=Path(__file__).parent
q=p.parent/'model2_v5_english_investigation_phase2'
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as fp:
  for block in iter(lambda:fp.read(2**20),b''):h.update(block)
 return h.hexdigest()
inputs=json.load(open(p/'input_hashes.json'))
for file,h in inputs.items():assert sha(file)==h,file
def read(f):return list(csv.DictReader(open(f,encoding='utf-8-sig',newline='')))
def rows(name):return read(p/(name+'.csv'))
d=rows('panel');a=rows('acoustic_inspection');e=rows('emission_comparison')
b=Path('D:/STT-60db-data/packed')
meta={m['id']:m for m in map(json.loads,open(b/'v1_cv27_india_dev.jsonl',encoding='utf8'))}
pr={r['id']:r for r in read(q/'paired.csv')}
assert len(d)==len(a)==len(pr)==len(meta)==400 and len(e)==800
assert len({r['id'] for r in d})==400
t=[json.load(open(q/f'trace{u}.json')) for u in [36200,36450]]
tok=json.load(open('tokenizers/cp_test4_v1.json',encoding='utf8'))['itos']
for i,(r,z) in enumerate(zip(d,a)):
 key=r['id'];m=meta[key]
 assert key==z['id'] and r['ref']==z['ref']==m['text']==pr[key]['ref']
 assert sha(m['audio_src'])==r['original_sha256']
 with open(b/(m['pcm_set']+'.pcm'),'rb') as f:
  f.seek(2*m['offset']);assert hashlib.sha256(f.read(2*m['n'])).hexdigest()==r['pcm_sha256']
 for j,u in enumerate(['36200','36450']):
  events=t[j][key]['events'];out=e[i*2+j]
  assert out['id']==key and out['update']==u
  seq=[[step,tok[k]] for step,k in events if k]
  assert json.loads(z['trace_'+u])==seq
  assert ''.join(c for step,c in seq)==pr[key][u]==z[['baseline','pilot'][j]]
  assert len(seq)==int(out['nonblank'])==int(pr[key]['tokens'+u])
  assert len(events)==int(out['decisions']) and int(out['blank_only'])==int(pr[key]['silent'+u])
  assert int(pr[key]['D'+u])==(len(z['deleted_'+u].split(' | ')) if z['deleted_'+u] else 0)
core=Counter(r['speaker'] for r in d if r['core']=='True')
assert len(core)==39 and max(core.values())==5 and sum(core.values())==160
assert len(rows('strata'))==100 and sum(int(v['n']) for v in rows('strata'))==400
assert len(rows('listen'))==164 and len(rows('word_edits'))==3316 and len(rows('frame_events'))==41273
assert all(v['listen']=='True' for v in a if int(v['D_delta'])>0)
for f in [p/'report.md',p/'controlled_experiment_design.md']:
 for ref in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8-sig')):
  assert ref=='audit.json' or (p/ref).is_file(),ref
for r in rows('quotas'):
 assert sum(int(r['b'+str(i)]) for i in range(5))==int(r['control']) and r['bracket']=='True'
assert sum(int(r['audio_samples']) for r in rows('quotas'))==1091662513
files={f.name:sha(f) for f in p.iterdir() if f.is_file() and f.name!='audit.json'}
for fn in ['panel.csv','acoustic_inspection.csv','emission_comparison.csv','duration_activity_analysis.csv','representative_examples.md','report.md','controlled_experiment_design.md']:assert fn in files
audit=dict(status='passed',inputs_sha256=inputs,outputs_sha256_excluding_audit=files,checks=dict(raw_audio=400,packed_slices=400,paired_refs=400,decoded_trace_matches=800,paired_steps=41273,speakers=39,core=160,core_cap=5,word_rows=3316,listen=164,quota_cells=14),limitations=['Same dev set, no external validation','No word-level listening adjudication or forced time alignment','Aggregate bounds only, no selected training records or joint compute proof'],training=False,inference=False)
with open(p/'audit.json','x') as f:json.dump(audit,f,indent=2)
assert all(sha(p/f)==h for f,h in files.items())
print(audit['checks'],len(files),len(inputs))
