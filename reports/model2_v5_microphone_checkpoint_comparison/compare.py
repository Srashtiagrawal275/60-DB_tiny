import sys, json, csv, hashlib, collections
from pathlib import Path
dst=Path(__file__).resolve().parent
root=dst.parents[1]
ref=dst.parent/'model2_v5_reference_error_investigation'
sys.path[:0]=[str(root),str(ref),str(root/'scripts'),str(Path(sys.prefix)/'live_deps')]
from src.streaming.live_v5 import load,CK,TOK,HASH,THASH,Session,torch,sf,soxr,np,sha
from review_live_v5 import normalize
from analysis import align,read,band,edit_distance

def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,rows):
    with (dst/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

torch.set_num_threads(2)
audit=CK.parent/'checkpoint_integrity.json'
pilot=dst.parent/'model2_v5_pilot250/preflight.json'
cfg=root/'configs/model2_v5_q2.yaml'
info=js(audit);pre=js(pilot)
paths={'avg':CK,**{str(r['update']):Path(r['path']) for r in info['sources']}}
inputs=[*paths.values(),audit,pilot,cfg,TOK,root/'configs/v5_r1_qualification.yaml',Path(__file__).resolve()]
inputs.extend(ref/f for f in ['completed_summary.csv','completed_scores.csv','completed_review.json','microphones.csv','completed.py','analysis.py'])
inputs.extend(root/f for f in ['scripts/review_live_v5.py','src/streaming/live_v5.py','src/streaming/v5_r1.py','src/models/zipformer2/asr_model.py','src/text/tokenizer.py','src/audio/features.py','src/evaluation/metrics.py'])
def hashes():return {str(p):sha(p) for p in inputs}
before=hashes()
assert sha(CK)==HASH==info['sha256'] and sha(TOK)==THASH==pre['config']['tokenizer']['sha256']
assert pre['config']['weights']['sha256']==info['sources'][0]['sha256']
assert set(paths)=={'avg','36200','36450'}
m,tok=load('cpu')
assert len(tok)==101 and tok.blank_id==0 and tok.itos_sha256()==js(TOK)['sha256_itos']
avg=torch.load(CK,map_location='cpu',weights_only=True)
assert avg['meta']['preset']==info['preset'] and avg['meta']['sources']==info['sources']
models={'avg':avg['model']}
for item in info['sources']:
    key=str(item['update']);p=paths[key]
    assert sha(p)==item['sha256']
    c=torch.load(p,map_location='cpu',weights_only=False)
    assert c['state']['update']==item['update']
    if key=='36200':
        assert c['meta']['preset']==info['preset'] and c['meta']['tokenizer_sha256']==tok.itos_sha256()
        assert all(c['tokenizer'][k]==v for k,v in js(TOK).items() if k!='note')
    models[key]=c['model']
    m.load_state_dict(c['model'],strict=True)
    del c
params=set(dict(m.named_parameters()))
for name,t in models['avg'].items():
    x,y=[models[k][name] for k in ['36200','36450']]
    assert x.shape==y.shape==t.shape and x.dtype==y.dtype==t.dtype
    if name in params:assert torch.equal(torch.lerp(x,y,.5),t)
    else:assert torch.equal(t,x) and torch.equal(t,y)

review=js(ref/'completed_review.json')
def prior(file):return [r for r in read(ref/file) if r['policy']=='app' and r['condition']=='capture']
expected=prior('completed_scores.csv')
summary=next(r for r in prior('completed_summary.csv') if r['group']=='all')
assert len(expected)==len(set(r['id'] for r in expected))==int(summary['n'])==14
index={r['id']:r for r in expected}
assert set(index)=={k for k,v in review['references'].items() if v}
included=[];excluded=[]
for row in read(ref/'microphones.csv'):
    k=row['id'];clip=int(row['clip']);raw=review['references'][k]
    assert review['order'][clip-1]==k
    if k not in index:
        assert raw is None
        excluded.append(dict(clip=clip,id=k,reason='Excluded in completed review, no reference'));continue
    exp=index[k];p=Path(row['path'])
    assert p.stem==k and sha(p)==row['sha256']
    inputs.append(p);before[str(p)]=row['sha256']
    x,sr=sf.read(p,dtype='float32',always_2d=True)
    sec=len(x)/sr
    assert np.isfinite(x).all() and abs(sec-float(exp['seconds']))<1e-6 and band(sec)==exp['band']
    assert raw.strip() and normalize(raw)==exp['reference'] and clip==int(exp['clip'])
    included.append(dict(clip=clip,id=k,path=str(p),rate=sr,channels=x.shape[1],seconds=sec,band=band(sec),language=exp['language_candidate'],original_reference=raw,reference=normalize(raw)))
assert len(included)==14 and len(excluded)==9 and len(set(r['id'] for r in included+excluded))==23
print('Validated inputs',len(included),pre['config_sha256']==sha(cfg),flush=True)
save('excluded.csv',excluded)
save('inputs.csv',included)
rows=[];pcm={}
@torch.inference_mode()
def run(key):
    m.load_state_dict(models[key],strict=True);m.eval()
    for r in included:
        k=r['id'];s=Session(m,tok,r['rate'],r['channels'])
        with sf.SoundFile(r['path']) as f:
            for y in f.blocks(blocksize=997,dtype='float32',always_2d=True):
                s.feed(y,s.count)
        pred=s.finish()
        assert pcm.setdefault(k,s.pcm.hexdigest())==s.pcm.hexdigest()
        a,b=r['reference'],normalize(pred)
        ops=align(a.split(),b.split());c=collections.Counter(op[0] for op in ops)
        n=len(a.split());w=len(ops)-c['M'];ce=edit_distance(a,b)
        assert edit_distance(a.split(),b.split())==w
        scores=dict(words=n,chars=len(a),W=w,C=ce,S=c['S'],D=c['D'],I=c['I'])
        if key=='avg':
            assert b==index[k]['hypothesis'] and all(int(index[k][z])==v for z,v in scores.items()),k
        rows.append(dict(checkpoint=key,**r,prediction=pred,normalized=b,**scores,WER=round(100*w/n,4),CER=round(100*ce/len(a),4)))
def totals(key,group):
    g=[r for r in rows if r['checkpoint']==key and group in ('all',r['language'],r['band'])]
    s={z:sum(r[z] for r in g) for z in ('words','chars','W','C','S','D','I')}
    wer=100*s['W']/s['words'];cer=100*s['C']/s['chars']
    return dict(checkpoint=key,group=group,n=len(g),seconds=round(sum(r['seconds'] for r in g),4),**s,WER=round(wer,4),CER=round(cer,4),word_accuracy=round(100-wer,4))
for key in paths:
    run(key);res=totals(key,'all');print(res,flush=True)
    if key=='avg':
        assert round(res['WER'],2)==float(summary['WER'])==64.18 and round(res['CER'],2)==float(summary['CER'])==35.52
        assert all(res[k]==int(summary[k]) for k in ['words','chars','W','C','S','D','I'])
assert len(rows)==42 and all({r['id'] for r in rows if r['checkpoint']==k}==set(index) for k in paths)
after=hashes();assert before==after
def compare(groups):
    table=[]
    for group in groups:
        avg=totals('avg',group)
        for key in ['36200','36450','avg']:
            r=totals(key,group)
            for error,den,name in [('W','words','WER'),('C','chars','CER')]:
                delta=100*(r[error]-avg[error])/avg[den]
                r[name+'_delta_pp']=round(delta,4);r[name+'_abs_pp']=round(abs(delta),4)
            table.append(r)
    return table
preds=[]
for r in included:
    g={s['checkpoint']:s for s in rows if s['id']==r['id']}
    entry={k:r[k] for k in ['clip','id','language','seconds','reference']}
    for key,v in g.items():
        for field in ['prediction','WER','CER','W','C','S','D','I']:entry[key+'_'+field]=v[field]
    entry['changed']=len(set(v['prediction'] for v in g.values()))>1
    preds.append(entry)
save('prediction_comparison.csv',preds)
save('per_recording_results.csv',rows)
save('checkpoint_comparison.csv',compare(['all']))
save('language_results.csv',compare(['en','hi','hi-en']))
save('duration_results.csv',compare(['4-8','8-15']))
config=dict(checkpoints={k:str(v) for k,v in paths.items()},preset=info['preset'],pilot_config=pre['config']['architecture'],pilot_config_hash_matches=sha(cfg)==pre['config_sha256'],tokenizer=TOK.name,itos_hash=tok.itos_sha256(),vocab=len(tok),blank=0,device='cpu',threads=2,torch=str(torch.__version__),numpy=np.__version__,soundfile=sf.__version__,soxr=getattr(soxr,'__version__','unknown'),inference='Session and V5Stream, eval, float32, LogMel 80, greedy RNN-T max 5 symbols/frame',audio='soundfile float32 997-frame replay blocks, channel mean, SoXR HQ streaming to 16 kHz',noise_suppression=False,normalization='review_live_v5.normalize, app/capture on both strings',scoring='analysis.align and edit_distance, corpus summed edits, word accuracy = 100 - WER percent',short='4 through 8 seconds',long='above 8 through 15 seconds',input_sha256=before,final_sha256=after,pcm_sha256=pcm,average_all_tensors_verified=True,average_per_clip_reproduced=True,recordings=included,excluded=excluded)
with (dst/'evaluation_config.json').open('x',encoding='utf8') as f:json.dump(config,f,indent=2,ensure_ascii=False)
