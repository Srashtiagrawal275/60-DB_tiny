"""Planning dry run only. Does not write training data."""
import csv,json,hashlib,re
from collections import Counter,defaultdict
from pathlib import Path
def rows(p):
    with open(p,encoding='utf8') as f:yield from map(json.loads,f)
out=Path('reports/phase1')
manifest=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==json.loads((out/'pcm_integrity.json').read_text())['sha256']
skip={r['id'] for r in rows('reports/model2_v5_pilot250/pilot.jsonl')}
skip.update(d['id'] for d in json.loads(Path('hf_access_test/v5_verify/panel.json').read_text()))
with open(out/'v5_r1_ctc.csv',encoding='utf8') as f:
    skip.update(r['id'] for r in csv.DictReader(f) if r['norm_reason']!='feasible')
for r in rows('experiments/v5/data_audit/rows.jsonl'):
    if r['cer'] is None or r['cer']>=.5 or r['extra_words_in_transcript'] or r['speech_missing_from_transcript'] or r['heard_issue'] or r['dup_audio']:
        skip.add(r['id'])
eligible=defaultdict(list)
for r in rows(manifest):
    s=r['source'];l=r['language'];t=r['text_norm'];a=r['n']/16000
    if r['id'] in skip or not 1<=a<=15 or (l=='hi' and re.search('[a-z]',t)):continue
    eligible[l,s].append(r)
# Planning only. Round-robin across groups, then duration and ending deficits.
quota={
'en':{'vaani_en':960,'en_cv21_india':600,'en_nisp':600,'en_cv27_india':240},
'hi-en':{'vaani_hi-en':1440,'hien_mucs_v1':960},
'hi':{'vaani_hi':1200,'hi_kathbath':480,'nisp_hi':360,'hi_cv27':360}}
used=Counter();picked=[];texts=set()
def bucket(d):
    n=d['n'];last=d['text_norm'].split()[-1]
    return (0 if n<64000 else 1 if n<128000 else 2, last if last in ('है','हैं') else '-')
def tie(d):return hashlib.sha256(d['id'].encode()).hexdigest()
for lang,sources in quota.items():
    for source,n in sources.items():
        queues=defaultdict(list)
        for d in sorted(eligible[lang,source],key=tie):queues[d['group']].append(d)
        dur=Counter();form=Counter();selected=0
        def priority(d):
            b,end=bucket(d)
            return dur[b]/[.25,.5,.25][b]+form[end]/{'है':.25,'हैं':.25,'-':.5}[end]
        for turn in range(10):
            for group,q in queues.items():
                if selected==n:break
                if used[group]>turn:continue
                opts=[d for d in q if d['text_norm'] not in texts]
                if not opts:continue
                d=min(opts,key=priority)
                b,end=bucket(d);dur[b]+=1;form[end]+=1
                picked.append(d);texts.add(d['text_norm']);used[group]+=1;selected+=1
        assert selected==n,(source,selected)
assert max(used.values())<=10 and len(picked)==len(texts)==7200
res=dict(quotas=quota,max_per_group=max(used.values()),groups=len(used),selection_hash=hashlib.sha256('\n'.join(d['id'] for d in picked).encode()).hexdigest())
for l in quota:
    rr=[d for d in picked if d['language']==l]
    res[l]=dict(hours=round(sum(d['n'] for d in rr)/57600000,3),groups=len({d['group'] for d in rr}),durations=Counter(bucket(d)[0] for d in rr),endings=Counter(bucket(d)[1] for d in rr))
print(res)
(out/'pilot_dry_run.json').write_text(json.dumps(res,indent=2))

