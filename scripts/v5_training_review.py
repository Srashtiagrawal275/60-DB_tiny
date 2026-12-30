"""Make a local-only transcript review. Training WAVs never enter the web app."""
import csv,io,wave,base64,random,html,hashlib
from v5_pilot_audio_check import dataset,pilot,out
def main():
    ds=dataset()
    rows=list(csv.DictReader((out/'training_probe.csv').open()))
    rng=random.Random(522)
    chosen=[]
    for source in sorted({r['source'] for r in rows}):
        group=[r for r in rows if r['source']==source]
        rng.shuffle(group)
        positives=[r for r in group if r['target']=='hain']
        negatives=[r for r in group if r['target']=='hai']
        chosen.append(min(negatives,key=lambda r:r['rnnt']!='hai'))
        first=min(positives,key=lambda r:(r['rnnt']!='hai',r['ctc']!='hain'))
        chosen.append(first)
        positives.remove(first)
        chosen.append(min(positives,key=lambda r:r['rnnt']!='hain'))
    rng.shuffle(chosen)
    assert len({r['pilot_index'] for r in chosen})==24
    body=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V5 training audio review</title><style>body{margin:auto;max-width:720px;padding:24px;background:#f0f5f9;color:#112d43;font:17px/1.5 system-ui}article{background:white;padding:18px;border-radius:14px;margin:18px 0}audio{display:block;width:100%;margin:12px 0}select,button{font:inherit;padding:8px;border-radius:8px}button{background:#114c55;color:white}header{position:sticky;top:0;background:#f0f5f9;padding:10px 0}summary,button{cursor:pointer}summary{margin-top:10px}h1{line-height:1.15}</style>
<h1>V5 · Training audio review</h1>
<p>Listen for है or हैं. Each written label contains one of these words. Choose what you hear before revealing the label. Use “Unclear” if the sound is ambiguous. Then check the whole sentence.</p>
<p>Keep this file local. Audio is embedded. Save your CSV before leaving the page.</p>
<header><button onclick="save()">Save review CSV</button> <span id="progress"></span></header>''']
    for j,r in enumerate(chosen,1):
        idx=int(r['pilot_index'])
        item=pilot[idx]
        raw=(ds.wav(idx)*32768).astype('<i2').tobytes()
        assert hashlib.blake2b(raw,digest_size=16).hexdigest()==item['digest']
        b=io.BytesIO()
        with wave.open(b,'wb') as f:
            f.setparams((1,2,16000,0,'NONE','NONE'))
            f.writeframes(raw)
        data=base64.b64encode(b.getvalue()).decode()
        body.append(f"""<article data-index="{idx}"><b>Recording {j:02}</b>
<audio controls preload="none" src="data:audio/wav;base64,{data}"></audio>
<label>Heard <select onchange="update()"><option value="">Select</option><option>है</option><option>हैं</option><option>Unclear</option><option>Neither</option></select></label>
<details><summary>Check the training label</summary><p>{html.escape(item['text_norm'])}</p>
<label>Full sentence <select onchange="update()"><option value="">Select</option><option>Matches</option><option>Mismatch</option><option>Unclear</option></select></label></details></article>""")
    body.append(r"""<script>
function rows(){return Array.from(document.querySelectorAll('article'),a=>[a.dataset.index,...Array.from(a.querySelectorAll('select'),s=>s.value)])}
function update(){document.getElementById('progress').textContent=rows().filter(r=>r.every(Boolean)).length+' / 24 complete'}
function save(){
 const data=['pilot_index,heard,sentence',...rows().map(r=>r.join(','))].join('\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+data],{type:'text/csv;charset=utf-8'}));a.download='v5-training-review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
update()</script></html>""")
    (out/'training_review.html').write_text(''.join(body),encoding='utf8')
if __name__=='__main__':main()
