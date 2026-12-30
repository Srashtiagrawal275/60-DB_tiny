from pathlib import Path
import json,re
p=Path(__file__).resolve().parent
s=(p/'dashboard.template.html').read_text(encoding='utf-8-sig')
src=(p/'dashboard.html').read_text(encoding='utf8')
rows=json.loads(src.split('const data=',1)[1].split(',audio=',1)[0])
for r in rows:
    r.pop('id')
    if r['clip']==21:
        for key in ['reference','prediction','original_reference','normalized']:r[key]='[Organisation name withheld]'
s=s.replace('const data=__ROWS__,audio=__AUDIO__,excluded=__EXCLUDED__;','const data='+json.dumps(rows,ensure_ascii=False).replace('<',r'\u003c')+',excluded=[6,7,11,12,13,14,19,20,23];')
s=re.sub(r'<audio .*?</audio>|.*?\$\(\'player\'\)\.src=.*?;\n','',s)
s=s.replace("$('player').pause();","").replace("$('player').focus","$('pick').focus")
s=s.replace('Listen and compare','Compare transcripts').replace('>Listen<','>Examples<').replace('Choose a clip to hear it.','Choose a clip to compare the three transcripts.').replace('Local results','Offline demo').replace('Microphone results','Microphone test results')
s=re.sub('<footer.*?</footer>','<footer class="hint">Model 2 V5 · 21 December 2026 · Offline results demo · Original audio and file paths omitted. Clip 21 text is withheld. All scores are unchanged.</footer>',s)
s=s.replace('<div id="insight"',"""<section class="panel" style="background:#102e51;color:white;border:0;padding:24px">
<div style="color:#82ead0;font-weight:600;font-size:13px;letter-spacing:1px">21 DEC 2026 &nbsp; / &nbsp; FULL TEST SUMMARY</div>
<h2 style="margin:8px 0;font-size:24px">Two models tied, with different mistakes</h2>
<p style="max-width:870px;color:#deebff">We tested 23 recordings and scored 14 with reviewed transcripts. The baseline and 50/50 average each made 43 word errors across 67 words. The pilot made 60. We recommend testing both leaders with more speakers before choosing a model.</p>
<div class="flex" style="margin-top:18px"><button data-example="3">Hinglish · Average wins</button><button data-example="18">English · Baseline wins</button><button data-example="9">Hindi · Compare errors</button></div>
</section>
<p class="muted" style="margin:12px 0">WER means word error rate. CER means character error rate. Lower values are better. Filters apply to the results below.</p>
<noscript>Open this saved file in a browser with JavaScript enabled for interactive comparisons.</noscript><div id="insight" """)
s=s.replace('<div class="transcripts" id="predictions"></div>', '<div class="transcripts" id="predictions"></div><p id="takeaway" class="muted"></p>')
s=s.replace("current=id;let r=", """current=id;
 $('takeaway').textContent=({3:'The average recovered मीटिंग थोड़ा and made three word errors. The baseline made five and the pilot made seven.',18:'The baseline retained “what”. Both other models predicted “bought”. All three heard “hey” as “he”.',9:'The average retained खाना and made one word error. The baseline missed that word and made two errors overall.'})[id]||'';
 let r=""")
s=s.replace('render();\n</script>',"""document.querySelectorAll('[data-example]').forEach(b=>b.onclick=()=>{
 $('reset').click();show(+b.dataset.example);$('listen').scrollIntoView()
});
render();
</script>""")
assert all(x not in s for x in ['__AUDIO__','data:audio','base64,','Users','engineers masters','player','__ROWS__'])
assert len(rows)==42 and len(s)<100000
(p/'V5-Microphone-Demo.html').write_text(s,encoding='utf8')
t=(p/'test_dashboard.js').read_text(encoding='utf-8-sig').replace("'dashboard.html'","'V5-Microphone-Demo.html'")
t=re.sub(r' for\(let r of clips\).*',""" for(let b of document.querySelectorAll('[data-example]')){b.click();ok(current===+b.dataset.example&&$('takeaway').textContent.length>10,'examples')}
 for(let r of clips){show(r.clip);ok($('predictions').children.length===3,'transcripts')}""",t)
(p/'test_manager.js').write_text(t,encoding='utf8')
