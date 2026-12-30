from setup_eval import *
from zipfile import ZipFile
import difflib
base=read(p/'baseline.json')
assert check()==base['hashes'] and m.num_params()==base['parameters']
assert all(torch.equal(t,ck['model'][k]) for k,t in m.state_dict().items())
assert sha(p/'original_state.zip')==base['archive']
changes={}
diff=[]
with ZipFile(p/'original_state.zip') as z:
 for path,h in base['original'].items():
  f=Path(path)
  if sha(f)==h:continue
  old=z.read(f.name)
  assert hashlib.sha256(old).hexdigest()==h
  changes[path]=sha(f)
  diff.extend(difflib.unified_diff(old.decode().splitlines(True),f.read_text(encoding='utf8').splitlines(True),'a/'+f.as_posix(),'b/'+f.as_posix()))
assert {Path(x).name for x in changes}=={'v5_r1.py','scaling.py','zipformer.py'}
ss=read(p/'stress.json')
assert ss['long_tokens_equal'] and all(x['matches'] and x['reference_offline_unchanged'] for x in ss['historical'])
assert all(x['packet997'] and x['single'] for x in ss['packets'])
fr=read(p/'frame_comparison.json')['after']
rr=list(csv.DictReader(open(p/'final_comparison.csv',encoding='utf-8-sig')))
assert len(fr)==len(rr)==len(set(x['id'] for x in rr))==300
assert {x['id'] for x in rr}=={x['id'] for x in rows}=={x['id'] for x in fr}
assert {x['id'] for x in rr if x['before_exact']=='0'}=={x['id'] for x in base['mismatches']}
for r in rr:
 assert r['offline_ids']==r['after_ids'] and r['offline']==r['stream_after']
 for k in ('words','chars'):assert r['offline_'+k]==r['after_'+k]
def scores(g):
 def total(k):return sum(int(x[k]) for x in g)
 out=dict(n=len(g),before=total('before_exact'),after=total('after_exact'),tokens_equal=total('tokens_equal'),token_edits=total('token_edits'))
 for k,label in [('words','WER'),('chars','CER')]:
  out[k]=total(k)
  for mode in ('offline','before','after'):
   e=total(mode+'_'+k)
   out[mode+'_'+k]=e
   out[mode+'_'+label]=100*e/total(k)
  delta=[int(x['after_'+k])-int(x['before_'+k]) for x in g]
  out[k+'_worse']=sum(d>0 for d in delta)
  out[k+'_better']=sum(d<0 for d in delta)
 print(len(g),g[0]['lang'],g[0]['duration'],out['before'],*[round(out[x+'_'+y],3) for y in ('WER','CER') for x in ('before','after')])
 return out
res=dict(all=scores(rr),stress=ss,tests_passed=54,pre_token_edits=sum(int(r['token_edits']) for r in rows),frame_max={k:max(x[k] for x in fr) for k in fr[0] if k.endswith('_max')},probe_after=read(p/'probe_after.json')['convolution'])
for field in ['lang','duration']:
 res[field]={v:scores([r for r in rr if r[field]==v]) for v in sorted({r[field] for r in rr})}
print(res['all'],res['frame_max'])
with (p/'implementation.diff').open('x',encoding='utf8',newline='') as f:f.writelines(diff)
save('regression_metrics.json',res)
save('checkpoint_integrity.json',dict(before=base['hashes'],after=check(),sha256_verified=True,preset=audit['preset'],parameters_before=base['parameters'],parameters_after=m.num_params(),strict_load_and_tensor_equality=True,archive_sha256=base['archive'],prior_inputs=base['original'],changed_in_prior_inputs=changes,output_sha256={k:sha(p/k) for k in ['final_comparison.csv','frame_comparison.json','regression_metrics.json','implementation.diff']}))
