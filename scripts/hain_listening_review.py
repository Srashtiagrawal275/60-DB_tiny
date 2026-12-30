"""Build a local, self-contained blind review page. No network or microphone."""
from pathlib import Path
import numpy as np
import csv,random,base64,io,wave,html
from collections import Counter
root=Path(__file__).resolve().parents[1]/'reports'
out=root/'v5_hain_replay'
src=root/'model2_v5_averaged_qualification'
def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))
rows=read(out/'pairs.csv')
refs=read(src/'paired_scores.csv')
pcm=np.load(src/'dev_audio.npz')
counts=Counter(r['index'] for r in rows)
rng=random.Random(659)
chosen=[]
for lang in ['hi','hi-en']:
    for target,ctc,positive,n in [('hain','hain',True,1),('hain','hain',False,2),('hain','hai',False,2),('hai','hain',False,1),('hai','hai',False,2)]:
        pool=[r for r in rows if r['lang']==lang and counts[r['index']]==1 and r['target']==target and r['prediction']=='hai' and r['ctc_form']==ctc and (float(r['greedy_nasal_advantage'])>0)==positive]
        chosen.extend(rng.sample(pool,n))
rng.shuffle(chosen)
page=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>V5 listening review</title>
<style>body{font:17px/1.5 system-ui;max-width:760px;margin:auto;padding:20px;background:#f3f6fa;color:#17314a}article{padding:20px;background:white;border-radius:15px;margin:16px 0}audio{width:100%}select,button{font:inherit;padding:8px;background:white;color:inherit;border:1px solid #52738c;border-radius:7px}summary,button{cursor:pointer}details{margin-top:12px}button{background:#164667;color:white}</style>
<h1>V5 · Hindi listening review</h1><p>Listen before opening the transcript. Pick what you hear, including uncertainty. Each reference contains one target word. Stored labels may be wrong. This targeted sample cannot measure overall accuracy.</p>
<p>Audio stays on this device. Save your choices before closing the page.</p>''']
for j,r in enumerate(chosen,1):
    d=refs[int(r['index'])]
    a=pcm[d['id']]
    assert a.dtype==np.int16 and a.ndim==1
    buf=io.BytesIO()
    with wave.open(buf,'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'))
        f.writeframes(a.tobytes())
    content=base64.b64encode(buf.getvalue()).decode()
    page.append(f"""<article><b>Clip {j:02}</b><audio preload="none" controls src="data:audio/wav;base64,{content}"></audio>
    <select aria-label="Clip {j} heard word" data-row="{int(r['index'])+2}"><option value="">Choose what you heard</option><option>है</option><option>हैं</option><option>Unclear</option><option>Neither</option></select>
    <details><summary>Reveal stored reference and model output</summary><p><b>Reference</b> {html.escape(d['reference'])}</p><p><b>Model</b> {html.escape(d['average'])}</p></details></article>""")
page.append('''<button onclick="save()">Save choices as CSV</button>
<script>function save(){
 const lines=['clip,source_csv_row,heard',...Array.from(document.querySelectorAll('select'),(x,i)=>[i+1,x.dataset.row,x.value].join(','))];
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\n')],{type:'text/csv;charset=utf-8'}));a.download='listening.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}</script></html>''')
assert len(chosen)==len({x['index'] for x in chosen})==16
(out/'listen.html').write_text(''.join(page),encoding='utf8')
