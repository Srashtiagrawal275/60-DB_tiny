"""Pilot listening panel. No model output, default answers or label changes."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,csv,wave,random,unicodedata
root=Path('hf_access_test/finetune_v1')
old=Path('experiments/v5/listening_validation')
out=Path('reports/phase1')
dest=root/'human'
dest.mkdir(exist_ok=True)
def load(p):
    with p.open(encoding='utf8') as f:yield from map(json.loads,f)
def build():
    sheet=list(csv.DictReader((old/'review_sheet.csv').open(encoding='utf-8-sig')))
    logs={r['clip_id']:r for r in load(old/'review_log.jsonl')}
    assert len(sheet)==len(set(r['clip_id'] for r in sheet))==204
    for r in sheet:
        if r['reviewer_decision']:assert logs[r['clip_id']]['reviewer_decision']==r['reviewer_decision']
        with wave.open(str(old/r['audio_path'])) as w:assert w.getnframes()>0
    ids={r['clip_id'] for r in sheet}
    pilot=list(load(root/'pilot.jsonl'))
    indices={i for i,r in enumerate(pilot) if r['id'] in ids}
    results=dict(legacy=len(sheet),decisions=Counter(r['reviewer_decision'] or 'pending' for r in sheet),pilot_overlap=len(indices))
    for name in ['full','review','pilot']:
        selected={r['id'] for r in load(root/(name+'.jsonl'))}
        results[name]=dict(overlap=len(ids & selected),decisions=Counter(r['reviewer_decision'] or 'pending' for r in sheet if r['clip_id'] in selected))
    byhash={d['digest']:i for i,d in enumerate(pilot)}
    for f in root.glob('ending*.wav'):
        with wave.open(str(f)) as w:
            indices.add(byhash[hashlib.blake2b(w.readframes(w.getnframes()),digest_size=16).hexdigest()])
    meta={}
    keys={r['id'] for r in pilot}
    for d in load(Path('experiments/v5/data_audit/rows.jsonl')):
        if d['id'] in keys:meta[d['id']]=d
    for i,d in enumerate(pilot):
        a=meta[d['id']]
        if a['act']<.2 or a['snr']<15:indices.add(i)
    for lang in ['en','hi','hi-en']:
        group=[(i,r) for i,r in enumerate(pilot) if r['language']==lang]
        for last in (['हैं','है'] if lang!='en' else ['']):
            options=[(i,r) for i,r in group if not last or r['text_norm'].split()[-1]==last]
            options.sort(key=lambda z:len(z[1]['text_norm'].split())/z[1]['n'],reverse=True)
            indices.update(i for i,r in options[:6])
    order=sorted(indices);random.Random(501).shuffle(order)
    rows=[]
    with (root/'pilot.pcm').open('rb') as pcm:
        for j,i in enumerate(order):
            d=pilot[i];pcm.seek(d['offset']*2);x=pcm.read(d['n']*2)
            assert hashlib.blake2b(x,digest_size=16).hexdigest()==d['digest']
            with wave.open(str(dest/f'{j}.wav'),'wb') as f:
                f.setparams((1,2,16000,d['n'],'NONE','NONE'));f.writeframes(x)
            rows.append(dict(id=d['digest'],label=d['text_norm'],language=d['language']))
    results.update(panel=len(rows),languages=Counter(r['language'] for r in rows),minutes=round(sum(pilot[i]['n'] for i in order)/960000,2))
    data=json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')
    key=hashlib.sha256(data.encode()).hexdigest()
    (dest/'panel.json').write_text(json.dumps(dict(panel=key,rows=rows)))
    template=Path('scripts/v5_human.html').read_text(encoding='utf-8-sig')
    (dest/'index.html').write_text(template.replace('ROWS_HERE',data).replace('KEY_HERE',key),encoding='utf8')
    (out/'human_status.json').write_text(json.dumps(results,indent=2))
    print(results)
def compare(files):
    panel=json.loads((dest/'panel.json').read_text())
    a,b=[json.loads(Path(p).read_text(encoding='utf8')) for p in files]
    assert a['reviewer'].strip().lower()!=b['reviewer'].strip().lower()
    def norm(t):return ' '.join(unicodedata.normalize('NFC',t).lower().split())
    statuses=Counter();cases=[]
    for d in [a,b]:
        assert d['panel']==panel['panel'] and d['reviewer'].strip()
        for x in d['answers'].values():assert x['decision'] in ['accept','correct','reject','unsure'] and x['edge'] in ['natural','cut','unsure'] and norm(x['text'])
    for i,r in enumerate(panel['rows']):
        x,y=[d['answers'].get(r['id']) for d in [a,b]]
        if not x or not y:status='pending'
        elif x['decision']==y['decision']=='accept' and x['edge']==y['edge']=='natural' and norm(x['text'])==norm(y['text'])==norm(r['label']):status='both_confirm'
        else:status='adjudicate'
        statuses[status]+=1;cases.append(dict(clip=i+1,status=status))
    (dest/'adjudication.json').write_text(json.dumps(cases,indent=2));print(statuses)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--compare',nargs=2)
    args=parser.parse_args()
    if args.compare:compare(args.compare)
    else:build()
