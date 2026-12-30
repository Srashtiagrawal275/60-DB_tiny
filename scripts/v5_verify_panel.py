"""Construct local blinded paired listening panel. No labels changed."""
import json,random,wave
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
work=Path('hf_access_test/v5_verify')
work.mkdir(exist_ok=True)
def rows(p):
    with open(p,encoding='utf8') as f:yield from map(json.loads,f)
pool={r['id']:r for r in rows('data/manifests/model2_v5_train_manual_filtered.jsonl')}
checks={r['id']:r for r in rows('experiments/v5/data_audit/rows.jsonl') if r['id'] in pool}
assert len(checks)==len(pool)
by=defaultdict(list);summary=defaultdict(Counter)
for k,r in checks.items():
    d=pool[k];lang=d['language'];c=summary[lang]
    c['total']+=1
    for flag in ('start_cut','end_cut','extra_words_in_transcript','speech_missing_from_transcript','dup_audio','label_issue','heard_issue'):
        c[flag]+=int(bool(r.get(flag)))
    if r['cer'] is None:continue
    c['cer_ge_50']+=int(r['cer']>=.5)
    if 2<=r['sec']<=14 and len(d['text_norm'].split())>=4:
        by[lang].append(k)
chosen=[];seen=set()
for lang in ['en','hi-en','hi']:
    def score(k):
        d=checks[k]
        return min(1,d['cer'])+.15*abs(1-d['len_ratio'])+.1*(bool(d['start_cut'])+bool(d['end_cut']))
    controls=defaultdict(list)
    for k in by[lang]:
        if checks[k]['cer']<=.15:controls[pool[k]['source']].append(k)
    n=Counter()
    for k in sorted(by[lang],key=score,reverse=True):
        d=pool[k];s=d['source']
        if d['group'] in seen or n[s]>=6:continue
        candidates=[j for j in controls[s] if pool[j]['group'] not in seen and pool[j]['group']!=d['group'] and abs(checks[j]['sec']-checks[k]['sec'])<=1]
        if not candidates:continue
        match=min(candidates,key=lambda j:abs(checks[j]['sec']-checks[k]['sec']))
        for tag,j in [('flag',k),('control',match)]:
            seen.add(pool[j]['group'])
            chosen.append(dict(pool[j],tag=tag,old_cer=checks[j]['cer'],pair=len(chosen)//2))
        n[s]+=1
        if sum(n.values())==12:break
    print(lang,n)
random.Random(215).shuffle(chosen)
maps={}
for i,d in enumerate(chosen):
    loc=d['pcm_set']
    if loc not in maps:maps[loc]=np.memmap(Path('D:/STT-60db-data/packed')/(loc+'.pcm'),dtype='<i2',mode='r')
    a=d['offset'];x=maps[loc][a:a+d['n']]
    assert len(x)==d['n']
    with wave.open(str(work/f'{i}.wav'),'wb') as f:
        f.setparams((1,2,16000,len(x),'NONE','NONE'));f.writeframes(x.tobytes())
(work/'panel.json').write_text(json.dumps(chosen))
Path('reports/phase1/v5_flags.json').write_text(json.dumps(summary,indent=2))
print(summary)
