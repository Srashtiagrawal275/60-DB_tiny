"""Materialize private pilot PCM, local full index and audit holds. Never train."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,os,runpy,random
import numpy as np
report=Path('reports/phase1')
dest=Path('hf_access_test/finetune_v1')
dest.mkdir(exist_ok=True)
expected=json.loads((report/'pilot_dry_run.json').read_text())['selection_hash']
s=runpy.run_path('scripts/v5_pilot_capacity.py')
assert s['res']['selection_hash']==expected=='82350d2365ab673999f61ceacd40a1067c239ad908751dc73fe1c6fc09fc282d'
picked=s['picked']; rows=s['rows']
root=Path('D:/STT-60db-data/packed')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def write(f,d):f.write(json.dumps(d,ensure_ascii=False)+'\n')
# One group of four per language per duration stratum in each update.
rng=random.Random(36200)
blocks=[]
for lang in ('en','hi-en','hi'):
    a=sorted((d for d in picked if d['language']==lang),key=lambda d:d['n'])
    parts=[]
    for k in range(0,2400,600):
        groups=[a[j:j+4] for j in range(k,k+600,4)]
        rng.shuffle(groups);parts.append(groups)
    blocks.extend(parts)
schedule=[]
for step in range(150):
    micros=[b[step] for b in blocks]
    rng.shuffle(micros)
    update=[d for micro in micros for d in micro]
    assert Counter(d['language'] for d in update)=={'en':16,'hi':16,'hi-en':16}
    schedule.extend(update)
assert len(set(d['id'] for d in schedule))==7200
with (report/'v5_r1_ctc.csv').open(encoding='utf8') as f:
    masked={r['id'] for r in csv.DictReader(f) if r['norm_reason']!='feasible'}
assert not masked.intersection(d['id'] for d in schedule)
maps={};offset=0;peak=0
with (dest/'pilot.pcm.tmp').open('wb') as audio,(dest/'pilot.jsonl.tmp').open('w',encoding='utf8') as meta:
    for d in schedule:
        loc=d['pcm_set']
        assert 'indicvoices' not in d['source']
        if loc not in maps:maps[loc]=np.memmap(root/(loc+'.pcm'),dtype='<i2',mode='r')
        x=maps[loc][d['offset']:d['offset']+d['n']]
        assert len(x)==d['n'] and x.max()!=x.min()
        r={k:d[k] for k in ['id','group','n','text','text_orig','text_norm','source','language']}
        r.update(digest=hashlib.blake2b(x,digest_size=16).hexdigest(),offset=offset,rnnt_only=False)
        write(meta,r);audio.write(x.tobytes());offset+=len(x)
assert (dest/'pilot.pcm.tmp').stat().st_size==offset*2
print('packed pilot',offset,flush=True)
panel={d['id'] for d in json.loads(Path('hf_access_test/v5_verify/panel.json').read_text()) if d['tag']=='flag'}
hold=set(panel)
for r in rows('experiments/v5/data_audit/rows.jsonl'):
    if r['cer'] is None or r['cer']>=.5 or r['extra_words_in_transcript'] or r['speech_missing_from_transcript'] or r['heard_issue'] or r['dup_audio']:hold.add(r['id'])
counts=Counter();samples=Counter()
with (dest/'full.jsonl.tmp').open('w',encoding='utf8') as full,(dest/'review.jsonl.tmp').open('w',encoding='utf8') as review:
    for d in rows(s['manifest']):
        assert 'indicvoices_r' not in d['source']
        d.update(pcm_set=(root/d['pcm_set']).as_posix(),rnnt_only=d['id'] in masked)
        # Records retained in baseline only when excluded from proposed clean full run.
        held=d['id'] in hold or d['rnnt_only'] or (d['language']=='hi' and s['re'].search('[a-z]',d['text_norm']))
        key='review' if held else d['language']
        counts[key]+=1;samples[key]+=d['n']
        write(review if held else full,d)
assert sum(counts.values())==181520
files={}
for name in ['pilot.jsonl','pilot.pcm','full.jsonl','review.jsonl']:
    tmp=dest/(name+'.tmp')
    files[name]=sha(tmp)
    os.replace(tmp,dest/name)
info=dict(selection_hash=expected,hashes=files,counts=counts,hours={k:round(n/57600000,4) for k,n in samples.items()},pilot_hours=offset/57600000,updates=150,microbatch=4,accumulation=12)
print(info)
(report/'prepared_v1.json').write_text(json.dumps(info,indent=2))
