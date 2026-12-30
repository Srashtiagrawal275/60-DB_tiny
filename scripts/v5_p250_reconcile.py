"""Reconcile every successful update against the locally frozen sample order."""
import hashlib,json,math,statistics as st
from pathlib import Path
p=Path('reports/model2_v5_pilot250')
read=lambda path:json.loads((p/path).read_text())
lines=lambda path:[json.loads(l) for l in (p/path).read_text(encoding='utf8').splitlines()]
pre=read('preflight.json')
trace=lines('kaggle/pilot.jsonl');plan=lines('pilot.jsonl')
steps=[r for r in trace if 'pilot_step' in r]
restore=[r for r in trace if r.get('event')=='restore']
assert len(steps)==250 and [r['step'] for r in restore]==[125,250]
assert trace[-1]['unique']==len({r['id'] for r in plan})==12000
assert trace[-1]['samples']==sum(x['n'] for x in plan)
assert trace[0]['migration']==pre['migration']
assert hashlib.sha256((p/'kaggle/model2_v5_p250_u036450.ckpt').read_bytes()).hexdigest()==restore[-1]['sha256']
assert hashlib.sha256((p/'pilot.jsonl').read_bytes()).hexdigest()==pre['pilot_sha256']
for name,key in [('configs/model2_v5_q2.yaml',None),('data/manifests/model2_v5_train_manual_filtered.jsonl','manifest'),('tokenizers/cp_test4_v1.json','tokenizer'),('experiments/v5/init/u036200_ctx8.ckpt','weights'),('C:/STT-60db-data-c/checkpoints/v4_full_run1/final_u036200.ckpt','continuation')]:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==(pre['config'][key]['sha256'] if key else pre['config_sha256'])
hours=pre['migration']['hours']
for i,s in enumerate(steps):
    assert (s['pilot_step'],s['update'],s['first_index'],s['last_index'])==(i+1,36201+i,48*i,48*i+47)
    n=sum(d['n'] for d in plan[48*i:48*i+48])
    assert s['seconds']==n/16000
    expected=.045*(1+((36200+i)/7500)**2)**(-.25)*(1+(hours/1624)**2)**(-.25)
    assert abs(s['lr']-expected)<1e-12 and s['scale']==65536 and not s['nonfinite']
    assert all(math.isfinite(s[k]) for k in ['loss','rnnt','ctc','grad_norm','duration'])
    assert min(s['tap_grad']+s['tap_change'])>0 and abs(s['loss']-s['rnnt']-.3*s['ctc'])<1e-6
    hours+=n/57600000
stats={}
for key in ['loss','rnnt','ctc','grad_norm','seconds','duration','lr']:
    vals=[s[key] for s in steps];stats[key]=dict(min=min(vals),max=max(vals),mean=st.mean(vals),median=st.median(vals))
gpu=[]
for i in range(2):
    gpu.append(dict(start=trace[0]['memory'][i],peak_allocated=max(s['memory'][i][2] for s in steps),peak_reserved=max(s['memory'][i][3] for s in steps),final=steps[-1]['memory'][i],utilization_mean_sample=st.mean(s['utilization_sample'][i] for s in steps if s['utilization_sample'][i]!=None)))
progress=[dict(first=j+1,last=j+25,**{k:st.mean(r[k] for r in steps[j:j+25]) for k in ['loss','ctc','rnnt','grad_norm','duration']}) for j in range(0,250,25)]
checks=read('rnnt_only.json')
assert len(checks)==135 and all(min(v)>0 for v in checks.values())
result=dict(preflight=pre,trace='kaggle/pilot.jsonl',gpu=gpu,stats=stats,progress=progress,restore=restore,complete=trace[-1],
            tap_min_grad=[min(s['tap_grad'][i] for s in steps) for i in range(6)],tap_min_change=[min(s['tap_change'][i] for s in steps) for i in range(6)],
            rnnt_only_checks=len(checks),hours_seen=hours,first_lr=steps[0]['lr'],last_lr=steps[-1]['lr'],training_seconds=sum(s['duration'] for s in steps))
(p/'reconciled.json').write_text(json.dumps(result,indent=2))
print(stats,gpu,result['tap_min_grad'],result['tap_min_change'],hours)
