from pathlib import Path
import json,csv,hashlib,collections
D=Path(__file__).resolve().parent
P=D.parent/'E05'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=read(P/'trained.json')
b=read(D/'replay/trained.json')
assert a['base']==b['base']
assert collections.Counter(b['schedule'])=={k:64 for k in [16,32,64,-1]}
assert all(set(b['schedule'][i:i+4])=={16,32,64,-1} for i in range(0,256,4))
rows=list(csv.DictReader((D/'scores.csv').open()))
assert len(rows)==60
def render(x):
    return ' | '.join(f"{r['wer']*100:.2f} / {r['nll']:.4f}" for r in x)
lines=['# E10 — Fixed versus varied encoder chunks','','## Development validation','','Each cell gives word error rate (%) / mean transducer loss. Same 36 clips with 457 reference words, original and competing speech at 12 dB. Evaluation always restores 16/128. No choice of checkpoint from the replay scores.','','| Updates | Fixed original | Fixed competing | Dynamic original | Dynamic competing |','|---:|---|---|---|---|','| 0 | '+render(a['base'])+' | '+render(b['base'])+' |']
for x,y in zip(a['arms']['diverse']['history'],b['arms']['dynamic']['history']):
    assert x['step']==y['step']
    lines.append(f"| {x['step']} | "+render(x['val'])+' | '+render(y['val'])+' |')
lines+=['','## Matched streaming replay at 256 updates','','240 original recordings, 171 group IDs, 80 per language. This is the reused E05 diagnostic panel. Scores use 20 ms packets, 320 ms encoder chunks and beam width four on CPU. Speech and café are added separately at 10 dB. Fast is an original recording with at least 3.5 reference words per second. Three views reuses each foreground three times. The confidence intervals resample whole groups 5,000 times with seed 7302. Negative change favors dynamic. Small slices and multiple comparisons are exploratory.','','| Slice | Language | N | V5 WER | Fixed WER | Dynamic WER | Dynamic minus fixed [95%] | Dynamic minus V5 [95%] |','|---|---|---:|---:|---:|---:|---|---|']
for i in range(0,len(rows),3):
    x,y,z=rows[i:i+3]
    def interval(k):return f"{float(z['delta_vs_'+(k[1:] or 'fixed')]):+.2f} [{float(z['lo'+k]):.2f}, {float(z['hi'+k]):.2f}]"
    lines.append(f"| {z['condition']} | {z['lang']} | {z['clips']} | "+' | '.join(f"{float(r['WER']):.2f}" for r in (x,y,z))+' | '+interval('')+' | '+interval('_V5')+' |')
lines+=['','See scores.csv for character error, substitution, deletion and insertion percentages. The evaluation checks all 720 waveform hashes against both saved arms. It also checks 30 token sequences for streaming versus chunk-masked offline parity.','']
(D/'results.md').write_text('\n'.join(lines),encoding='utf8')
files=[D.parents[1]/'reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt',D.parents[1]/'tokenizers/cp_test4_v1.json',P/'diverse.jsonl',P/'reserved.jsonl',P/'trained.json',P/'diverse_256.pt',*sorted((D/'replay').glob('dynamic*.pt')),*sorted(D.glob('*.py')),D/'scores.csv',D/'replay/trained.json']
assert sha(files[0])=='bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a'
assert sha(files[1])=='31b9e2af4b8429e2aaa4bc59a144ac6c1c9064f2bf6b87e936877372aab338c7'
(D/'checksums.txt').write_text(''.join(sha(f)+'  '+str(f.relative_to(D.parents[1]))+'\n' for f in files))
