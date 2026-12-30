import json,random,base64,io,wave,collections,hashlib
from pathlib import Path
p=Path('hf_access_test/finetune_v1/full.jsonl')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='039291019807ad50e18a68ff9cabd00758e6f63a40c96c23634a252a433144d9'
pool=collections.defaultdict(list)
for line in p.open(encoding='utf8'):
 r=json.loads(line);pool[r['language']].append(r)
rng=random.Random(221236450)
samples=[rng.sample(pool[l],30) for l in ('en','hi-en','hi')]
rows=[]
for triple in zip(*samples):
 for r in triple:
  with open(r['pcm_set']+'.pcm','rb') as f:
   f.seek(2*r['offset']);x=f.read(2*r['n']);assert len(x)==2*r['n']
  b=io.BytesIO()
  with wave.open(b,'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(x)
  rows.append(dict(id=r['id'],lang=r['language'],text=r['text_norm'],duration=r['n']/16000,audio=base64.b64encode(b.getvalue()).decode()))
print(len(rows),sum(r['duration'] for r in rows))
page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Speech review · 90 clips</title>
<style>body{max-width:740px;margin:4vh auto;padding:18px;background:#f1f5f7;color:#13334b;font:17px system-ui}main{background:white;border-radius:18px;padding:22px}button,select,input{padding:10px;border:1px solid #9ab0be;border-radius:8px;font:inherit;margin:4px}button{background:#125865;color:white;cursor:pointer}label{display:inline-block;margin:5px}audio,progress{width:100%}h2{line-height:1.55}small{color:#456}#note{width:90%}</style>
<h1>Speech review</h1><div id=stats></div><progress id=bar max=90></progress>
<main><b id=title></b><p>Listen once, then reveal the transcript. Ignore punctuation and capitalization. Mark missing, added or wrong words as a mismatch.</p>
<audio controls id=player></audio><button id=reveal>Show transcript</button><h2 id=ref hidden></h2>
<div id=fields></div><input id=note placeholder="Optional correction, accent if known, or noise type"><p id=msg></p>
<button id=prev>Back</button><button id=next>Save &amp; next</button><button id=resume>First unfinished</button></main>
<p><button id=save>Export ratings</button><label>Restore ratings <input type=file id=restore accept=".json"></label></p>
<small>Private local review. Export after each session. Only identify accents you know. Unsure is a valid answer. Phone-like sound does not establish the recording device.</small>
<script>
const data=DATAHERE, key='stt90-221236450', el=x=>document.getElementById(x);
let ratings={},i=0;
try{ratings=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
const options={Transcript:['Match','Mismatch','Unsure'],Noise:['Quiet','Noticeable','Masks words','Unsure'],Speed:['Slow','Normal','Fast','Unsure'],Style:['Reading','Conversation','Spontaneous monologue','Unsure'],Sound:['Clear','Phone-like or muffled','Clipped or cut','Unsure']};
for(let [k,v] of Object.entries(options)) el('fields').innerHTML+='<label>'+k+'<br><select id="'+k+'"><option value="">Choose</option>'+v.map(x=>'<option>'+x+'</option>').join('')+'</select></label>';
function complete(r){return r&&Object.keys(options).every(k=>options[k].includes(r[k]))}
function first(){let j=data.findIndex((d,n)=>!complete(ratings[n]));return j<0?89:j}
function show(){
 let d=data[i],r=ratings[i]||{},n=Object.values(ratings).filter(complete).length;
 el('bar').value=n;el('stats').textContent=n+' / 90 rated · '+(n==90?'Finished. Export ratings now.':'Export after each group of 30.');
 el('title').textContent='Session '+(1+Math.floor(i/30))+' of 3 · Clip '+(i+1)+' · '+({'en':'English','hi-en':'Hinglish','hi':'Hindi'})[d.lang];
 el('player').src='data:audio/wav;base64,'+d.audio;el('ref').textContent=d.text;el('ref').hidden=true;
 for(let k in options)el(k).value=r[k]||'';el('note').value=r.note||'';el('msg').textContent=''
}
el('reveal').onclick=()=>el('ref').hidden=false;
el('next').onclick=()=>{
 let r={id:data[i].id,lang:data[i].lang,note:el('note').value};for(let k in options)r[k]=el(k).value;
 if(el('ref').hidden||!complete(r)){el('msg').textContent='Reveal transcript and choose all five ratings.';return}
 ratings[i]=r;let warn='';try{localStorage.setItem(key,JSON.stringify(ratings))}catch{warn='Browser storage unavailable. Export before closing.'}
 let stop=i%30==29;i=Math.min(89,i+1);show();el('msg').textContent=(stop?'Session saved. Export ratings now. ':'')+warn
};
el('prev').onclick=()=>{i=Math.max(0,i-1);show()};el('resume').onclick=()=>{i=first();show()};
el('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(ratings,null,2)],{type:'application/json'}));a.download='speech-ratings-'+Object.keys(ratings).length+'.json';a.click()};
el('restore').onchange=async e=>{try{let v=JSON.parse(await e.target.files[0].text());if(!Object.entries(v).every(([n,r])=>complete(r)&&data[n].id===r.id))throw Error();ratings={...v,...ratings};i=first();show()}catch{alert('Choose an exported ratings file from this review.')}};
i=first();show()
</script>"""
Path('hf_access_test/Review90.html').write_text(page.replace('DATAHERE',json.dumps(rows).replace('<',r'\u003c')),encoding='utf8')
