"""Re-score saved V5 predictions and stratify errors. No recording or weight writes."""
import csv, json, hashlib, re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

root=Path(__file__).resolve().parents[1]
reports=root/'reports'
src=reports/'model2_v5_averaged_qualification'
out=reports/'v5_language_audit'
out.mkdir(exist_ok=True)

def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def align(a,b):
    # Prefer diagonal, then deletion, then insertion, matching the prior scorer.
    m=[list(range(len(b)+1))]
    for i,x in enumerate(a,1):
        p=m[-1]
        r=[i]
        for j,y in enumerate(b,1):
            r.append(p[j-1] if x==y else 1+min(p[j-1],p[j],r[-1]))
        m.append(r)
    i,j=len(a),len(b)
    ops=[]
    while i or j:
        if i and j and m[i][j]==m[i-1][j-1]+(a[i-1]!=b[j-1]):
            i-=1;j-=1
            ops.append(('M' if a[i]==b[j] else 'S',a[i],b[j],i))
        elif i and m[i][j]==1+m[i-1][j]:
            i-=1
            ops.append(('D',a[i],'',i))
        else:
            j-=1
            ops.append(('I','',b[j],i))
    return ops[::-1]

def script(w):
    lat=bool(re.search('[a-zA-Z]',w))
    dev=bool(re.search('[\u0900-\u097f]',w))
    return 'latin' if lat and not dev else 'dev' if dev and not lat else 'other'

def ratio(n,d):
    return round(100*n/d,2) if d else None

def summarize(tag,group,rr):
    v=Counter()
    for r in rr:
        for k in ('words','chars','S','D','I','C','edits','exact','clipped','unknown'):
            v[k]+=r[k] or 0
    if rr[0]['clipped'] is None:v['clipped']=None
    return dict(panel=tag,slice=group,clips=len(rr),groups=len(set(r['speaker'] for r in rr)),**v,
                WER=ratio(v['edits'],v['words']),CER=ratio(v['C'],v['chars']),
                S_pct=ratio(v['S'],v['words']),D_pct=ratio(v['D'],v['words']),I_pct=ratio(v['I'],v['words']))

def main():
    ck=src/'model2_v5_avg_36200_36450_50_50.ckpt'
    assert hashlib.sha256(ck.read_bytes()).hexdigest()=='bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a'
    vocab=set(json.loads((root/'tokenizers/cp_test4_v1.json').read_text(encoding='utf8'))['itos'])
    train=Counter()
    forms=['\u0939\u0948','\u0939\u0948\u0902']
    pilot_forms=Counter()
    training_texts=defaultdict(Counter)
    durations=defaultdict(Counter)
    evidence=[]
    rng=np.random.default_rng(521)
    pool=defaultdict(Counter)
    groups=defaultdict(set)
    pilots={json.loads(line)['id'] for line in (reports/'model2_v5_pilot250/pilot.jsonl').open(encoding='utf8')}
    manifest=root/'data/manifests/model2_v5_train_manual_filtered.jsonl'
    with manifest.open(encoding='utf8') as f:
        for line in f:
            d=json.loads(line)
            tokens=d['text_norm'].split()
            train.update(tokens)
            if d['id'] in pilots:pilot_forms.update(tokens)
            training_texts[d['language']][d['text_norm']]+=1
            durations[d['language']][d['group']]+=d['n']
            for k in [(d['language'],'all'),(d['language'],d['source'])]:
                pool[k].update(clips=1,samples=d['n'],pilot=int(d['id'] in pilots),changed=int(d['text_norm']!=d['text_orig']))
                groups[k].add(d['group'])
    assert sum(v['clips'] for (l,s),v in pool.items() if s=='all')==181520
    write('training.csv',[dict(lang=l,source=s,clips=v['clips'],hours=round(v['samples']/57600000,3),
        speakers=len(groups[l,s]),pilot=v['pilot'],changed=v['changed']) for (l,s),v in sorted(pool.items())])
    write('diversity.csv',[dict(lang=l,distinct_texts=len(v),repeated_rows=sum(v.values())-len(v),
        top10_group_hour_pct=ratio(sum(n for _,n in durations[l].most_common(10)),sum(durations[l].values())),
        empty_text=v[''],unsupported_occurrences=sum(count for text,count in v.items() if set(text)-vocab))
        for l,v in training_texts.items()])
    pred={r['id']:r['hyp'] for r in json.loads((src/'average_dev.json').read_text(encoding='utf8'))}
    rows=list(csv.DictReader((src/'paired_scores.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len(pred)==1778
    audio=np.load(src/'dev_audio.npz')
    detail=[];rank=[];slices=[];patterns=[];terms=[];review=[]
    for tag in ['en','hi-en','hi','extra-en']:
        rr=[];pairs=defaultdict(Counter);freq=Counter();miss=Counter();bins=defaultdict(Counter)
        for idx,d in enumerate(rows):
            if (d['lang'] if d['source'].startswith('vaani') else 'extra-en')!=tag:continue
            a=d['reference'].strip();b=d['average'].strip()
            assert pred[d['id']].strip()==b
            words=a.split()
            stat={}
            for kind,ref,hyp in [('word',words,b.split()),('char',a,b)]:
                ops=align(ref,hyp)
                counts=Counter()
                for op,x,y,i in ops:
                    counts[op]+=1
                    if op!='M':pairs[kind,op][x,y]+=1
                    if kind!='word' or op=='I':continue
                    freq[x]+=1
                    if op!='M':miss[x]+=1
                    switch=any(0<=j<len(words) and {script(words[j]),script(x)}=={'latin','dev'} for j in (i-1,i+1))
                    keys=['script_'+script(x),'train_'+('unseen' if train[x]==0 else '1-9' if train[x]<10 else '10-99' if train[x]<100 else '100+'),
                          'position_'+('last' if i==len(words)-1 else 'first' if i==0 else 'middle')]
                    if tag=='hi-en':keys.append('switch_neighbor' if switch else 'other_position')
                    for k in keys:
                        bins[k][op]+=1
                        bins[k]['cross']+=int(op=='S' and {script(x),script(y)}=={'latin','dev'})
                if kind=='word':stat={k:counts[k] for k in 'SDI'}
                else:stat['C']=sum(counts[k] for k in 'SDI')
            assert all(stat[k]==int(d['average_'+k]) for k in stat)
            contrast=active=clipped=None
            if d['id'] in audio:
                pcm=audio[d['id']].astype(np.float64)/32768
                levels=10*np.log10((pcm[:len(pcm)//320*320].reshape(-1,320)**2).mean(1)+1e-12)
                lo,hi=np.percentile(levels,[10,95])
                contrast=round(hi-lo,2)
                active=round(hi,2)
                clipped=int(np.max(abs(pcm))>=32767/32768)
            edits=sum(stat[k] for k in 'SDI')
            r=dict(panel=tag,index=idx,seconds=float(d['seconds']),wps=float(d['wps']),contrast=contrast,
                active_dbfs=active,clipped=clipped,unknown=sum(ch not in vocab for ch in a),
                words=len(words),chars=len(a),**stat,edits=edits,exact=int(a==b))
            detail.append(r)
            rr.append(dict(r,speaker=d['speaker']))
        speakers=sorted({r['speaker'] for r in rr})
        grouped=np.zeros((len(speakers),4))
        for r in rr: grouped[speakers.index(r['speaker'])]+=[r[k] for k in ['edits','words','C','chars']]
        draws=rng.multinomial(len(speakers),np.ones(len(speakers))/len(speakers),size=5000)@grouped
        intervals=np.percentile(100*draws[:,[0,2]]/draws[:,[1,3]],[2.5,97.5],axis=0).round(2)
        for form in forms:
            evidence.append(dict(panel=tag,word=form,train=train[form],pilot=pilot_forms[form],reference=freq[form],
                matched=freq[form]-miss[form],**{k:sum(rows[r['index']][k].split().count(form) for r in rr) for k in ['baseline','average']},
                wer_low=intervals[0,0],wer_high=intervals[1,0],cer_low=intervals[0,1],cer_high=intervals[1,1]))
        slices.append(summarize(tag,'all',rr))
        for key in ('wps','active_dbfs','contrast','seconds'):
            if rr[0][key] is None:continue
            ordered=sorted(rr,key=lambda r:r[key])
            for q in range(4):
                part=ordered[q*len(rr)//4:(q+1)*len(rr)//4]
                slices.append(summarize(tag,f"{key} Q{q+1} {part[0][key]:.2f}-{part[-1][key]:.2f}",part))
        for k,v in sorted(bins.items()):
            n=sum(v[t] for t in 'MSD')
            patterns.append(dict(panel=tag,bucket=k,tokens=n,S=v['S'],D=v['D'],cross_script=v['cross'],miss_pct=ratio(v['S']+v['D'],n)))
        for (kind,op),ctr in pairs.items():
            for (x,y),n in ctr.most_common(50):
                rank.append(dict(panel=tag,unit=kind,operation=op,reference=x.replace(' ','[space]'),prediction=y.replace(' ','[space]'),count=n))
        for x,n in miss.most_common(100):
            terms.append(dict(panel=tag,word=x,misses=n,occurrences=freq[x],miss_pct=ratio(n,freq[x]),manifest_count=train[x]))
        for r in sorted(rr,key=lambda z:-z['edits'])[:12]:
            review.append(dict(panel=tag,source_csv_row=r['index']+2,edits=r['edits'],words=r['words'],seconds=r['seconds']))
    for file,table in [('forms_and_intervals',evidence),('slices',slices),('patterns',patterns),('confusions',rank),('words',terms),('clips',detail),('review',review)]:
        write(file+'.csv',table)

if __name__=='__main__':main()
