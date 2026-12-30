from pathlib import Path
import json,collections,base64,wave,io
src=Path('hf_access_test/Review90.html').read_text(encoding='utf8')
head,s=src.split('const data=',1)
raw,tail=s.split(', key=',1)
rows=json.loads(raw)[:12]
assert len(set(d['id'] for d in rows))==12 and set(collections.Counter(d['lang'] for d in rows).values())=={4}
for d in rows:
 with wave.open(io.BytesIO(base64.b64decode(d['audio']))) as w:assert w.getnframes()==round(16000*d['duration'])
print(sum(d['duration'] for d in rows))
head=head.replace('90 clips','12 clips').replace('max=90','max=12').replace('after each session','when finished').replace('</main>','</main><pre id="summary" style="white-space:pre-wrap"></pre>')
tail=tail.replace('stt90','stt12').replace('89','11').replace('90','12').replace('Export after each group of 30.','One session of 12 clips.').replace("'Session '+(1+Math.floor(i/30))+' of 3 · Clip '","'Clip '").replace('i%30==29','i==11').replace("stop?'Session saved. Export ratings now. '","stop&&first()==11&&Object.keys(ratings).length===12?'Export ratings now. '").replace('let v=JSON.parse(await e.target.files[0].text());','let v=Object.fromEntries(Object.entries(JSON.parse(await e.target.files[0].text())).filter(([k])=>Number(k)<12));').replace("a.download='speech-ratings-'","a.download='speech-ratings-short-'")
tail=tail.replace("el('bar').value=n;", """el('summary').textContent=['Listening results · sample only',...['en','hi-en','hi','All'].map(l=>{
 const a=Object.values(ratings).filter(r=>complete(r)&&(l==='All'||r.lang===l));
 const count=(k,x)=>a.filter(r=>r[k]===x).length;
 const judged=a.length-count('Transcript','Unsure');
 return l+' · '+count('Transcript','Mismatch')+' mismatches out of '+judged+' judged, '+(a.length-judged)+' unsure, '+count('Speed','Fast')+' fast, '+(count('Noise','Noticeable')+count('Noise','Masks words'))+' noisy, '+count('Style','Conversation')+' conversational'
})].join('\\n');
 el('bar').value=n;""")
Path('hf_access_test/Review12.html').write_text(head+'const data='+json.dumps(rows).replace('<',r'\u003c')+', key='+tail,encoding='utf8')
