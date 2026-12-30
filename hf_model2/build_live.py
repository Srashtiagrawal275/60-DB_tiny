from pathlib import Path
import shutil,hashlib,json
base=Path(__file__).resolve().parent
p=base/'live'
p.mkdir(exist_ok=True)
src=base/'static'
def read(n):return (src/n).read_text(encoding='utf-8-sig')
assets={'meta':'metadata.json','wasm':'ort-wasm-simd-threaded.wasm','encoder':'encoder.onnx','decoder':'decoder.onnx','joiner':'joiner.onnx'}
spec=[]
for k,n in assets.items():
    b=(src/n).read_bytes()
    spec.append([k,n,len(b),hashlib.sha256(b).hexdigest()])
    shutil.copyfile(src/n,p/n)
for n in ['worker.js','capture.js','ORT-LICENSE.txt','ICEFALL-LICENSE.txt']:shutil.copyfile(src/n,p/n)
examples=[{k:r[k] for k in ['language','wav','file']} for r in json.loads((base/'examples.json').read_text(encoding='utf8')) if r['file'].endswith('01.wav')]
assert len(examples)==3
(p/'samples.js').write_text('const examples='+json.dumps(examples)+';',encoding='utf8')
html=read('index.html').replace('<div class="grid">','''<div style="padding:14px 16px;background:#e3f4ef;border-radius:12px;margin-top:18px;color:#125944">
<b id="cache">Preparing your demo…</b><progress id="loading" max="1" value="0"></progress>
<div class="hint">The first visit downloads about 78 MB. Keep this tab open for instant repeat tests. Use the same browser to reuse saved model files.</div></div>
<div class="grid">''').replace('<p class="hint"><b>Try saying</b>', '''<section style="margin-bottom:18px"><h2>Run a sample</h2><div class="row" id="examples"></div><small>These Vaani clips run through Model 2 in your browser. Press play to hear the selected sample.</small></section>
<p class="hint"><b>Try saying</b>''').replace('<script src="app.js','<script src="samples.js"></script><script src="app.js')
help_section, end = html.rsplit('</details>', 1)
html=(help_section + '''<p>Model files remain in this browser until removed or evicted. Audio and transcripts are never added to the model cache.</p><button id="forget" disabled>Remove cached model</button></details>''' + end).replace('Audio stays in your browser.', 'Audio stays in your browser. <a href="./" target="_blank" rel="noopener">Open in a new tab</a> if microphone access is blocked.')
(p/'index.html').write_text(html,encoding='utf8')
app=read('app.js')
cache="""const cacheName='60db-v5-fp32-bc27db34';
const specs=SPEC;
const saved=$('cache');
const buttons=examples.map(sample=>{
  const b=document.createElement('button');
  b.textContent=sample.language;b.disabled=true;
  b.onclick=()=>{
    const bytes=Uint8Array.from(atob(sample.wav),c=>c.charCodeAt(0));
    setClip(new File([bytes],sample.file,{type:'audio/wav'}));
    $('go').click();
  };
  $('examples').append(b);return b;
});
$('forget').onclick=async()=>{
  try{await caches.delete(cacheName);saved.textContent='Local cache cleared. The current tab is still ready.'}
  catch{saved.textContent='Your browser controls local storage.'}
};
async function digest(buf){
  const bytes=new Uint8Array(await crypto.subtle.digest('SHA-256',buf));
  return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');
}
async function fetchAssets(){
  let store;
  try{store=await caches.open(cacheName)}catch{}
  const assets={},total=specs.reduce((a,x)=>a+x[2],0);
  const bytes={},hits=new Set();
  let cached=0;
  function progress(){
    const n=Object.values(bytes).reduce((a,b)=>a+b,0);
    $('loading').value=n/total;
    saved.textContent='Preparing model · '+(n/1e6).toFixed(1)+' / '+(total/1e6).toFixed(1)+' MB';
  }
  await Promise.all(specs.map(async([key,file,size,hash])=>{
    const id=new URL('./cache-'+hash,location.href).href;
    let data;
    try{
      const hit=await store?.match(id);
      if(hit){
        const buf=await hit.arrayBuffer();
        if(buf.byteLength===size && await digest(buf)===hash){data=buf;hits.add(key);cached++}
      }
    }catch{}
    if(!data){
      for(let attempt=0;attempt<3;attempt++){
        try{
          const res=await fetch('./'+file,{credentials:'same-origin'});
          if(!res.ok||res.headers.get('content-type')?.includes('text/html'))throw Error('Access failed for '+file);
          const reader=res.body.getReader(),array=new Uint8Array(size);
          let offset=0;
          while(true){
            const {done,value}=await reader.read();if(done)break;
            array.set(value,offset);offset+=value.length;bytes[key]=offset;progress();
          }
          if(offset!==size||await digest(array.buffer)!==hash)throw Error('Incomplete download of '+file);
          data=array.buffer;break;
        }catch(e){
          if(attempt===2)throw Error(file+' unavailable. Check your connection and sign in to the private Space.');
          await new Promise(resolve=>setTimeout(resolve,1000*(attempt+1)));
        }
      }
      if(store)try{await store.put(id,new Response(data.slice(0)));cached++}catch{}
    }
    bytes[key]=size;progress();
    assets[key]=key==='meta'?JSON.parse(new TextDecoder().decode(data)):data;
  }));
  $('loading').hidden=true;
  saved.textContent=hits.size===specs.length?'Model loaded from this browser · no model download':cached===specs.length?'Model saved in this browser · ready for repeat use':'Model kept in memory · keep this tab open';
  $('forget').disabled=!cached;
  status('Starting the speech engine…');
  return assets;
}
""".replace('SPEC',json.dumps(spec))
app=app[:app.index('async function fetchAssets')]+cache+app[app.index('function busy'):]
app=app.replace('function busy(on){','function busy(on){\n  for(const b of buttons)b.disabled=on;')
(p/'app.js').write_text(app,encoding='utf8')
(p/'README.md').write_text("""---
title: 60db Model 2 Live
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
models:
- 60db-ai/model-2-v5-stt
---
# 60db Model 2 live inference

The private demo runs the FP32 ONNX average of updates 36,200 and 36,450 in your browser. Use a recent desktop browser with WebAssembly SIMD. The first visit fetches about 78 MB. Keep the tab open to reuse the initialized model. If browser storage is available the app verifies and caches the model files for subsequent visits. Private browsing, storage eviction or changing devices may cause a fresh download. Authorized members can access the weights. Use a trusted device and remove the model cache on shared devices.

Record speech, choose an audio file, or select one of three Vaani development examples. These samples are transcribed on demand. No audio leaves the browser through the app. The model card documents benchmark limitations. See the included icefall and ONNX Runtime license notices.
""",encoding='utf8')
