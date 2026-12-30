"""Package evaluation failures and low-error controls for private listening."""
import csv, base64, html, io, random, wave
from pathlib import Path
import soundfile as sf
import numpy as np
root=Path(__file__).resolve().parents[1]/'reports'
p=root/'model2_v5_averaged_qualification'
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read(p/'paired_scores.csv')
targets=read(root/'v5_language_audit/review.csv')
clips=[int(r['source_csv_row'])-2 for r in targets]
assert len(set(clips))==48
for tag in ['en','hi','hi-en','extra-en']:
    pool=[i for i,r in enumerate(rows) if (r['lang'] if r['source'].startswith('vaani') else 'extra-en')==tag and i not in clips]
    # Closest-duration controls from the best-scoring quartile for each source.
    pool.sort(key=lambda i:float(rows[i]['average_WER']))
    pool=pool[:len(pool)//4]
    for r in [t for t in targets if t['panel']==tag][:3]:
        j=min(pool,key=lambda i:abs(float(rows[i]['seconds'])-float(r['seconds'])))
        clips.append(j);pool.remove(j)
random.Random(659).shuffle(clips)
audio=np.load(p/'dev_audio.npz')
dest=root/'v5_decoder_audit/evaluation_review.html'
with dest.open('w',encoding='utf8') as f:
    f.write("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>V5 validation review</title>
<style>body{font:17px/1.55 system-ui;margin:auto;max-width:740px;background:#edf4fa;color:#17364e;padding:20px}article{padding:18px;background:white;border-radius:12px;margin:14px 0}audio,textarea{display:block;width:100%;margin:10px 0}button,textarea,select{font:inherit}button{padding:10px;background:#164862;color:white;border-radius:8px}header{position:sticky;top:0;background:#edf4fa;padding:10px}summary{cursor:pointer}</style>
<h1>V5 evaluation review</h1><p>Transcribe what you hear before revealing the stored text. Mark competing speakers, ambiguous endings, spelling differences or label errors. Save before closing. Keep these recordings local.</p>
<header><button onclick="save()">Save responses</button></header>""")
    for j,i in enumerate(clips,1):
        r=rows[i];name=r['id']
        if name in audio:x=audio[name]
        else:
            file=Path('D:/STT-60db-data/raw/en_cv28_india_v5/flac16k')/(name.split(':')[1][:-4]+'.flac')
            x,sr=sf.read(file,dtype='int16')
            assert sr==16000
        assert len(x)==round(float(r['seconds'])*16000) and x.ndim==1 and x.dtype==np.int16
        b=io.BytesIO()
        with wave.open(b,'wb') as wav:
            wav.setparams((1,2,16000,0,'NONE','NONE'))
            wav.writeframes(x.tobytes())
        data=base64.b64encode(b.getvalue()).decode()
        f.write(f"""<article data-row="{i+2}"><b>Clip {j:02} / 60</b>
<audio controls preload="none" src="data:audio/wav;base64,{data}"></audio>
<textarea aria-label="Heard transcript" placeholder="Your transcript"></textarea>
<details><summary>Check reference and prediction</summary><p>Reference — {html.escape(r['reference'])}</p>
<p>Prediction — {html.escape(r['average'])}</p><select aria-label="Assessment">
<option>Pending</option><option>Reference correct</option><option>Label mismatch</option><option>Spelling or script difference</option><option>Unclear ending</option><option>Competing speech</option><option>Other ambiguity</option></select></details></article>""")
    f.write("""<script>function save(){
const rows=Array.from(document.querySelectorAll('article'),a=>({row:+a.dataset.row,heard:a.querySelector('textarea').value,assessment:a.querySelector('select').value}));
const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(rows)],{type:'application/json'}));link.download='v5-review.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),5000)
}</script></html>""")
