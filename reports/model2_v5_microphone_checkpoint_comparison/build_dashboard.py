"""Build the offline comparison dashboard from the frozen evaluation."""
import csv, json, re, base64, hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
def read(name):
    with (p/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
rows=read('per_recording_results.csv')
inputs=read('inputs.csv')
summary=read('checkpoint_comparison.csv')
cfg=json.loads((p/'evaluation_config.json').read_text(encoding='utf8'))
assert len(rows)==42 and len(inputs)==14
assert cfg['input_sha256']==cfg['final_sha256']
prior=p.parent/'model2_v5_reference_error_investigation'
lookup={r['id']:r for r in csv.DictReader((prior/'microphones.csv').open(encoding='utf-8-sig'))}
players=dict(re.findall(r'id="c(\d+)".*?base64,([^"]+)',(prior/'listen.html').read_text(encoding='utf8')))
audio={}
for item in inputs:
    file=Path(item['path'])
    assert hashlib.sha256(file.read_bytes()).hexdigest()==cfg['input_sha256'][str(file)]
    group=[r for r in rows if r['id']==item['id']]
    assert len(group)==3 and {r['checkpoint'] for r in group}=={'avg','36200','36450'}
    assert all(r['clip']==item['clip'] and r['reference']==item['reference'] for r in group)
    assert lookup[item['id']]['clip']==item['clip'] and lookup[item['id']]['sha256']==cfg['input_sha256'][str(file)]
    audio[item['clip']]=players[item['clip']]
for s in summary:
    g=[r for r in rows if r['checkpoint']==s['checkpoint']]
    for k in 'W C S D I words chars'.split():assert sum(int(r[k]) for r in g)==int(s[k])
for r in rows:
    for k in ['path','rate','channels']:r.pop(k)
    for k in 'clip words chars W C S D I'.split():r[k]=int(r[k])
    for k in 'seconds WER CER'.split():r[k]=float(r[k])
def encode(x):return json.dumps(x,ensure_ascii=False).replace('<',r'\u003c')
html=(p/'dashboard.template.html').read_text(encoding='utf-8-sig')
html=html.replace('__ROWS__',encode(rows)).replace('__AUDIO__',encode(audio)).replace('__EXCLUDED__',encode([r['clip'] for r in read('excluded.csv')]))
(p/'dashboard.html').write_text(html,encoding='utf8')
