// Local process bridge to the official, external TinyASR WASM ABI.
const fs=require('node:fs'),path=require('node:path'),z=require('node:zlib'),crypto=require('node:crypto');
const [dir,lang,mode]=process.argv.slice(2);
const digests={
 'gu-bn-pa-si-or-as.tzf.gz':'5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d',
 'ta-te-kn-ml.tzf.gz':'650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853',
 'tinyasr.wasm':'248e159af2ef58c7fbfa7f6258520de76e2c7c246389df0bbe48373ec403c9d3',
 'en-ru-uk.tzf.gz':'5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53',
 'hi-mr-ur.tzf.gz':'e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed',
 'silero_vad.onnx.gz':'4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13'
};
function read(n){
 const b=fs.readFileSync(path.join(dir,n));
 if(crypto.createHash('sha256').update(b).digest('hex')!==digests[n])throw Error('Unexpected asset '+n);
 return b;
}
const api=new WebAssembly.Instance(new WebAssembly.Module(read('tinyasr.wasm')),{env:{now:()=>performance.now()/1000}}).exports;
const mem=()=>Buffer.from(api.memory.buffer);
function put(b){const p=api.tinyasr_alloc(b.length);b.copy(mem(),p);return p}
function asset(n){const b=z.gunzipSync(read(n));return [put(b),b.length]}
const pack={"hi": "hi-mr-ur", "mr": "hi-mr-ur", "ur": "hi-mr-ur", "en": "en-ru-uk", "ru": "en-ru-uk", "uk": "en-ru-uk", "gu": "gu-bn-pa-si-or-as", "bn": "gu-bn-pa-si-or-as", "pa": "gu-bn-pa-si-or-as", "si": "gu-bn-pa-si-or-as", "or": "gu-bn-pa-si-or-as", "as": "gu-bn-pa-si-or-as", "ta": "ta-te-kn-ml", "te": "ta-te-kn-ml", "kn": "ta-te-kn-ml", "ml": "ta-te-kn-ml"}[lang];
const weights=asset(pack+'.tzf.gz'),vad=asset('silero_vad.onnx.gz');
const err=api.tinyasr_alloc(512),model=api.tinyasr_load(...weights,...vad,err,512);
if(!model)throw Error('Model initialization failed');
for(const b of [weights,vad])api.tinyasr_dealloc(...b);
const tag=put(Buffer.from(lang+'\0')),ptr=api.tinyasr_alloc(1280),live=mode==='live';
const session=live?api.tinyasr_session_new(model,tag,0,api.tinyasr_clock(),4,0):api.tinyasr_file_new(model,tag,4);
if(!session)throw Error('Cannot create session');
function parse(p){if(!p)throw Error('No event');const m=mem();return JSON.parse(m.toString('utf8',p,m.indexOf(0,p)))}
function send(v){process.stdout.write(JSON.stringify(v)+'\n')}
let words=[],last='';
function render(ws){return ws.reduce((s,w)=>s+(s&&!w.join&&!w.text.startsWith('\n')?' ':'')+w.text,'')}
function events(p){
 for(const e of parse(p)){
  if(e.type==='replace')words=e.words;
  else if(e.type==='commit')words.push(...e.words);
  else if(e.type!=='partial')continue;
  const text=render(e.type==='partial'?words.concat(e.open,e.tail):words);
  if(text!==last){send({type:'transcription',text,is_final:false});last=text}
 }
}
function drain(){let p;while((p=api.tinyasr_file_next(session)))words.push(...parse(p))}
let tail=Buffer.alloc(0),count=0;
function push(b){
 const f=new Float32Array(b.length/2);
 for(let i=0;i<f.length;i++)f[i]=b.readInt16LE(i*2)/32768;
 Buffer.from(f.buffer).copy(mem(),ptr);count+=f.length;
 if(live)events(api.tinyasr_session_push(session,ptr,f.length));
 else{api.tinyasr_file_push(session,ptr,f.length);drain()}
}
send({type:'ready',model:'TinyASR',pack,language:lang,chunk_ms:api.tinyasr_chunk_ms(model)});
process.stdin.on('data',buf=>{
 const data=Buffer.concat([tail,buf]);let i=0;
 for(;i+640<=data.length;i+=640)push(data.subarray(i,i+640));
 tail=Buffer.from(data.subarray(i));
});
process.stdin.on('end',()=>{
 if(tail.length)push(tail);
 if(live){events(api.tinyasr_session_finish(session));api.tinyasr_session_free(session)}
 else{api.tinyasr_file_finish(session);drain();api.tinyasr_file_free(session)}
 send({type:'transcription',model:'TinyASR',pack,language:lang,text:render(words),is_final:true,speech_final:true,duration:count/16000,words});
});