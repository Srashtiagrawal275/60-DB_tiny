from pathlib import Path
import json,pandas as pd,numpy as np,hashlib
p=Path(__file__).parent
def read(n):return json.load(open(p/n,encoding='utf8'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
check=read('checkpoint_integrity.json')
for r in check['sources']+[dict(path=check['checkpoint'],sha256=check['sha256'])]:assert sha(r['path'])==r['sha256']
df=pd.read_csv(p/'paired_scores.csv',keep_default_na=False)
assert len(df)==df.id.nunique()==1778 and df.average_empty.sum()==df.baseline_empty.sum()==0
z=df[df.source.str.startswith('vaani')];rng=np.random.default_rng(36200)
def measure(g):
 out=dict(n=len(g),groups=g.speaker.nunique(),hours=g.seconds.sum()/3600)
 for model in ['baseline','average']:
  m=g.add_prefix('') if False else g
  out[model]={k:int(m[model+'_'+k].sum()) for k in ['words','chars','S','D','I','C','edits','empty','repeats']}
  r=out[model];assert r['edits']==r['S']+r['D']+r['I']
  r.update(WER=100*r['edits']/r['words'],CER=100*r['C']/r['chars'])
 x=g.groupby('speaker')[['delta_edits','delta_C','baseline_words','baseline_chars']].sum().values
 n=len(x);a=np.vstack([rng.multinomial(n,[1/n]*n,size=500)@x for _ in range(20)])
 for i,k in enumerate(['WER','CER']):
  out[k+'_delta_ci95']=np.percentile(100*a[:,i]/a[:,i+2],[2.5,97.5]).tolist()
 return out
main={l:measure(g) for l,g in z.groupby('lang')}
for l,g in z.groupby('lang'):
 for flag,v in g.groupby(g.seconds<4):main[l]['short' if flag else 'long']=measure(v)
print(main['en'])
cv=measure(df[(df.source=='en_cv28_india')&~df.id.str.endswith('18212576.mp3')])
print('cv63',cv['baseline']['WER'],cv['average']['WER'])
st=read('streaming_metrics.json');dc=read('decoder_comparison.json');meas=read('measured.json')
mis=[dict(id=r['id'],seconds=r['seconds'],frames=r['frames'],stream=r['stream'],offline=r['offline']) for r in read('cpu_details.json') if not r['offline_match']]
out=dict(decision='Offline controlled shadow evaluation only. Streaming exact parity failed. No production release.',training=False,checkpoint=check,primary_vaani=main,primary_n=len(z),primary_hours=z.seconds.sum()/3600,supplemental_cv28_excluding_v2_pool_speaker=cv,all_scored_including_supplement=meas,bootstrap='10000 paired speaker cluster percentile resamples, seed 36200, average minus baseline pp',streaming=st,stream_discrepancies=mis,additional_paced=read('paced.json'),decoding=dc,limitations=['Corpus-level human transcription QC, no individual re-listening','CV28 assigned future train role, broad South Asia label, one historical candidate speaker','Device and room diversity not verified','No natural sustained live microphone or target-device trial'],dev_shards=read('dev_shards.json'),sha256={f.name:sha(f) for f in p.iterdir() if f.is_file()})
with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2,ensure_ascii=False)
print(len(z),z.seconds.sum()/3600,len(z.speaker.unique()),len(read('summary.json')['sha256']))
