from common_eval import *
from collections import Counter
import pandas as pd
source=p/'offline_streaming_comparison.csv'
df=pd.read_csv(source,keep_default_na=False)
assert len(df)==df.id.nunique()==300 and set(df.groupby('lang').size())=={100}
assert not set(df.id)&{r['id'] for r in read(q/'new_greedy.json')['trials']}
assert all(tok.decode(json.loads(r.offline_tokens))==r.offline and tok.decode(json.loads(r.stream_tokens))==r.stream for r in df.itertuples())
df['features']=(df.samples-400)//160+1
df['tail']=((df.features-7)//2)%16
df['extra_context']=((df.samples-400)%160!=0)&(df.features%2==0)
df['prefix_diff']=False
def agg(g):
 dur=g.seconds.sum();n=len(g)
 r=dict(clips=n,speakers=g.group.nunique(),seconds=dur,agreement=int(g.exact.sum()),agreement_pct=100*g.exact.mean(),token_exact=int(g.token_exact.sum()),token_edits=int(g.token_edits.sum()),offline_token_count=sum(len(json.loads(s)) for s in g.offline_tokens),stream_token_count=sum(len(json.loads(s)) for s in g.stream_tokens),encoder_steps=int(g.frames.sum()),stream_rtf=g.stream_s.sum()/dur,offline_rtf=g.offline_s.sum()/dur,partial_clips=int(sum(g.partial_count>0)),pushes_over_320ms=int(g.over_320ms.sum()))
 for k in ['offline','stream']:
  r[k+'_WER']=100*g[k+'_word_edits'].sum()/g.words.sum()
  r[k+'_CER']=100*g[k+'_char_edits'].sum()/g.chars.sum()
  r[k+'_word_edits']=int(g[k+'_word_edits'].sum());r[k+'_char_edits']=int(g[k+'_char_edits'].sum())
 for k in ['first_partial_s','final_flush_ms','end_to_final_ms','rtf']:
  arr=pd.to_numeric(g[k],errors='coerce').dropna()
  r[k]=dict(median=arr.median(),p95=arr.quantile(.95))
 return r
out=dict(all=agg(df),language={k:agg(g) for k,g in df.groupby('lang')},duration={k:agg(g) for k,g in df.groupby('duration')},strata={str(k):agg(g) for k,g in df.groupby(['lang','duration'])},block_size={str(k):dict(n=len(g),disagree=int((g.exact==0).sum())) for k,g in df.groupby('tail')},mode='prerecorded single utterance CPU FP32, 2 torch threads, warm model, scheduled 320 ms packet arrivals simulated; no microphone',checkpoint=audit,hashes={str(f):sha(f) for f in [source,p/'discrepancy_analysis.csv',q/'dev_audio.npz',q/'paired_scores.csv',Path('src/streaming/v5_r1.py'),Path('src/models/zipformer2/asr_model.py'),Path('src/models/zipformer2/scaling.py'),Path('src/models/zipformer2/zipformer.py'),Path('src/models/zipformer2/subsampling.py'),Path('src/audio/features.py')]})
print(out['all'])
for k in ['language','duration']:
 for key,v in out[k].items():print(key,*[round(v[key],4) for key in ['agreement','offline_WER','stream_WER','offline_CER','stream_CER','token_edits','stream_rtf']],v['first_partial_s'],v['end_to_final_ms'])
print(out['block_size'])
print(df[df.exact==0][['lang','seconds','first_different_index','token_edits','tokens_on_flush','tail','extra_context']].to_string(index=False))
print('net',Counter(np.sign(df.stream_word_edits-df.offline_word_edits)))
audio=np.load(q/'dev_audio.npz')
replays=[]
with torch.inference_mode():
 for r in df[df.exact==0].itertuples():
  w=torch.tensor(audio[r.id].astype(np.float32)/32768)
  s=V5Stream(m);a=[]
  for chunk in w.split(997):a.extend(s.push(chunk))
  before=len(a)
  a.extend(s.push(w[:0],final=True))
  b=V5Stream(m).push(w,final=True)
  assert torch.equal(w,torch.tensor(audio[r.id].astype(np.float32)/32768))
  off=json.loads(r.offline_tokens);st=json.loads(r.stream_tokens)
  replays.append(dict(id=r.id,small_packets=a==st,one_push=b==st,offline_prefix=off[:before]==a[:before],preflush_tokens=before,tail_size=r.tail,extra_context=r.extra_context))
check()
out.update(disagreement_replays=replays,checkpoint_hashes_verified=True,real_microphone=False,legacy_loader=read(p/'trace.json')['loader'],prior_reproduced=2)
print('matches',len(replays),[sum(r[k] for r in replays) for k in ['small_packets','one_push','offline_prefix']])
save('streaming_metrics.json',out)
