"""Reference-only scoring and grouped paired intervals. All predictors are blind to text."""
import sys,os,hashlib,json,csv,unicodedata as ud,re,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from scripts.audit_v5_languages import align
from src.evaluation.metrics import edit_distance
def rows(n):
    return [json.loads(s) for s in (D/(n+'.jsonl')).read_text(encoding='utf8').splitlines()]
def write(n,a):
    with (D/n).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def norm(x):
    x=ud.normalize('NFC',x).lower().replace('’',"'")
    def clean(i,ch):
        if not ud.category(ch).startswith('P'):return ch
        if i and i+1<len(x):
            if x[i-1].isdigit() and x[i+1].isdigit():return ch
            if ch=="'" and x[i-1].isalpha() and x[i+1].isalpha():return ch
        if ch in '%#@&':return ch
        return ' '
    return ' '.join(''.join(clean(i,ch) for i,ch in enumerate(x)).split())
def script(x):
    return ('L' if re.search('[a-zA-Z]',x) else '')+('D' if re.search('[\u0900-\u097f]',x) else '')
def stats(a,b):
    ref=a.split();hyp=b.split();ops=Counter(k for k,*_ in align(ref,hyp))
    err=sum(ops[k] for k in 'SDI')
    assert err==edit_distance(ref,hyp)
    ce=edit_distance(a,b)
    return dict(S=ops['S'],D=ops['D'],I=ops['I'],WE=err,CE=ce,W=len(ref),C=len(a),wer=100*err/len(ref),cer=100*ce/len(a),exact=int(a==b))
modes=['greedy','beam','live','file','file1','snapshot']
contrasts=[('beam','greedy'),('live','greedy'),('live','beam'),('file','beam'),('file','live'),('file','file1'),('file1','greedy')]
def records(control=False):
    samples=rows('panel');assert len(samples)==(36 if control else 324) and len(set(r['group'] for r in samples))==(36 if control else 108)
    by={};runs=[]
    for m in modes[:-1]:
        by[m]={}
        for name in ([m] if m in modes[:2] else [m+'_en'] if control else [m+'_en',m+'_hi']):
            rs=rows(name)
            assert all(r['error'] is None for r in rs),name
            for r in rs:
                assert r['uid'] not in by[m]
                by[m][r['uid']]=r
            runs.append((name,rs))
        assert len(by[m])==len(samples)
    for r in samples:
        r['study']='control' if control else 'main'
        r['duration']=r['n']/16000;r['speed']='fast' if r['wps']>=3.5 else 'normal'
        r['length']='short' if r['duration']<3 else 'medium' if r['duration']<6 else 'long'
        r['status']='exploratory' if r['lang']=='hi-en' else 'supported'
        r['norm_ref']=norm(r['ref']);r['results']={}
        for m in modes:
            v=dict(by[m if m!='snapshot' else 'live'][r['uid']])
            if m=='snapshot':v=dict(hyp=v['preFinish'],error=None)
            r['results'][m]=dict(**v,norm_hyp=norm(v['hyp']),raw=stats(r['ref'],v['hyp']),normalized=stats(r['norm_ref'],norm(v['hyp'])))
    with (D/'recording_predictions.jsonl').open('w',encoding='utf8') as f:
        for r in samples:print(json.dumps(r,ensure_ascii=False),file=f)
    return samples,runs
def cpu(samples,runs):
    meta={r['uid']:r for r in samples};results=[]
    for name,rs in runs:
        cfg=json.loads((D/(name+'.json')).read_text())
        for l in ['all','en','hi','hi-en']:
            a=[r for r in rs[1:] if l=='all' or meta[r['uid']]['lang']==l]
            if not a:continue
            sec=sum(meta[r['uid']]['n']/16000 for r in a)
            def q(k,pct):
                v=[r[k]*1000 for r in a if r[k]!=None]
                return round(np.percentile(v,pct),2) if v else ''
            results.append(dict(run=name,warm_lang=l,warm_n=len(a),threads=1,cold_uid=rs[0]['uid'],load_ms=1000*cfg['load'],first_infer_ms=1000*rs[0]['elapsed'],cold_total_ms=1000*(cfg['load']+rs[0]['elapsed']),loaded_mib=cfg['rss']/2**20,peak_process_mib=max(r['peak'] for r in rs)/2**20,bytes=cfg.get('bytes') or next(iter(cfg['files'].values()))['bytes'],rtf=sum(r['elapsed'] for r in a)/sec,cpu_rtf=sum(r['cpu'] for r in a)/sec,compute_p50=q('elapsed',50),compute_p95=q('elapsed',95),first_n=sum(r['first']!=None for r in a),first_p50=q('first',50),first_p95=q('first',95),after_audio_p50=q('final',50),after_audio_p95=q('final',95)))
    write('cpu_benchmark.csv',results)
def split_rows(samples):
    splits=defaultdict(list)
    for r in samples:
        for lang in [r['lang']]+(['supported_pool'] if r['lang']!='hi-en' else []):
            for c in ([r['condition']] if r['study']=='control' else [r['condition'],'all_views']):
                for k in ['all','speed','length','panel','source']:
                    splits[lang,c,k,r.get(k,'all')].append(r)
    return splits
def calc(samples):
    results=[];comp=[];rng=np.random.default_rng(808)
    for (lang,c,axis,level),rs in split_rows(samples).items():
        groups={}
        ix=np.array([groups.setdefault(r['group'],len(groups)) for r in rs])
        n=len(groups)
        info=dict(lang=lang,condition=c,axis=axis,level=level,n=len(rs),groups=n,hours=sum(r['duration'] for r in rs)/3600)
        weights=rng.multinomial(n,np.ones(n)/n,size=5000).astype(float)
        for policy in ['raw','normalized']:
            estimates={};draws={}
            for mode in modes:
                values=[r['results'][mode][policy] for r in rs]
                a=np.array([[v[k] for k in ['WE','CE','W','C','S','D','I','exact']] for v in values])
                totals=a.sum(0);we,ce,w,ch,s,d,i,ex=totals
                def score(a):return 100*a[...,:2]/a[...,2:4]
                estimates[mode]=score(totals)
                b=np.zeros((n,4));np.add.at(b,ix,a[:,:4])
                draws[mode]=score(weights@b)
                results.append(dict(**info,policy=policy,mode=mode,wer=100*we/w,cer=100*ce/ch,macro_wer=np.mean([v['wer'] for v in values]),macro_cer=np.mean([v['cer'] for v in values]),exact_pct=100*ex/len(values),words=w,chars=ch,S=s,D=d,I=i,sub_pct=100*s/w,del_pct=100*d/w,ins_pct=100*i/w))
            for m,baseline in contrasts:
                delta=estimates[m]-estimates[baseline]
                lo,hi=np.percentile(draws[m]-draws[baseline],[2.5,97.5],axis=0)
                comp.append(dict(**info,policy=policy,mode=m,baseline=baseline,delta_wer=delta[0],lo=lo[0],hi=hi[0],delta_cer=delta[1],cer_lo=lo[1],cer_hi=hi[1],wer_evidence='small slice' if n<10 else 'lower' if hi[0]<0 else 'higher' if lo[0]>0 else 'inconclusive'))
    write('accuracy_results.csv',results);write('paired.csv',comp)
if __name__=='__main__':
    root=D
    D=root/'control'
    ctrl,jobs=records(True);cpu(ctrl,jobs)
    D=root
    samples,runs=records();cpu(samples,runs)
    with (D/'recording_predictions.jsonl').open('a',encoding='utf8') as f:
        for r in ctrl:print(json.dumps(r,ensure_ascii=False),file=f)
    calc(samples+ctrl)
    D=root/'isolated'
    if (D/'file1_hi.jsonl').exists():
        small=rows('panel');jobs=[(k,rows(k)) for k,_ in runs]
        for name,rs in jobs:
            assert len(rs)==(24 if '_' not in name else 8 if name.endswith('_en') else 16)
            assert not any(r['error'] for r in rs)
        cpu(small,jobs)

