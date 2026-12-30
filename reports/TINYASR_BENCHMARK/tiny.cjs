'use strict';
// Host for the unmodified, externally stored official single-thread WebAssembly binary.
const fs=require('fs'),path=require('path'),crypto=require('crypto'),zlib=require('zlib');
const [base,lang,mode,probe]=process.argv.slice(2);
const pack=lang==='hi'?'hi-mr-ur':'en-ru-uk';
const read=n=>fs.readFileSync(path.join(base,n)), dest=n=>path.join(__dirname,process.env.E08_ISO||'',n);
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const clock=()=>performance.now()/1000;
const meta=JSON.parse(read('meta.json'));
const start=clock(),wad=read('tinyasr.wasm');
if(hash(wad)!=='248e159af2ef58c7fbfa7f6258520de76e2c7c246389df0bbe48373ec403c9d3')throw Error('wasm identity');
const api=new WebAssembly.Instance(new WebAssembly.Module(wad),{env:{now:clock}}).exports;
const mem=()=>Buffer.from(api.memory.buffer);
function string(p){if(!p)throw Error('missing result');const m=mem();return m.toString('utf8',p,m.indexOf(0,p))}
function write(b){const p=api.tinyasr_alloc(b.length);b.copy(mem(),p);return p}
const files={};
function asset(n){
 const b=read(n),info=meta.siblings.find(f=>f.rfilename==='models/'+n);
 if(hash(b)!==info.lfs.sha256)throw Error(n);
 const raw=zlib.gunzipSync(b);files[n]={bytes:b.length,expanded:raw.length,sha:hash(b)};
 return [write(raw),raw.length]
}
const asr=asset(pack+'.tzf.gz'),vad=asset('silero_vad.onnx.gz'),err=api.tinyasr_alloc(512);
const model=api.tinyasr_load(...asr,...vad,err,512);
if(!model)throw Error(string(err));
for(const b of [asr,vad])api.tinyasr_dealloc(...b);
const tag=write(Buffer.from(lang+'\0')),ptr=api.tinyasr_alloc(1280);
const about={load:clock()-start,rss:process.memoryUsage().rss,files,pack,lang,mode,node:process.version,chunk:api.tinyasr_chunk_ms(model),languages:Array.from({length:api.tinyasr_lang_count(model)},(_,i)=>string(api.tinyasr_lang(model,i)))};
console.log(about);
const stem=mode+'_'+lang;
if(!probe)fs.writeFileSync(dest(stem+'.json'),JSON.stringify(about),{flag:'wx'});
function render(ws){
 let out='';
 for(const w of ws){if(out&&!w.join&&!w.text.startsWith('\n'))out+=' ';out+=w.text}
 return out
}
function run(buf){
 const cpu=process.cpuUsage(),t=clock(),live=mode==='live';
 const s=live?api.tinyasr_session_new(model,tag,0,api.tinyasr_clock(),4,0):api.tinyasr_file_new(model,tag,mode==='file1'?1:4);
 if(!s)throw Error('session creation failed');
 let words=[],partial='',first=null,ready=clock()-t;
 const handle=p=>{
   const ev=JSON.parse(string(p));
   for(const e of ev){
     if(e.type==='partial')partial=render([...words,...e.open,...e.tail]);
     if(e.type==='commit'||e.type==='replace'){
        words=e.type==='replace'?e.words:words.concat(e.words);partial=render(words)
     }
   }
 };
 const drain=()=>{let p;while((p=api.tinyasr_file_next(s)))words.push(...JSON.parse(string(p)))};
 for(let i=0;i<buf.length;i+=1280){
    const a=clock(),piece=buf.subarray(i,i+1280);piece.copy(mem(),ptr);
    if(live)handle(api.tinyasr_session_push(s,ptr,piece.length/4));
    else {api.tinyasr_file_push(s,ptr,piece.length/4);drain()}
    ready=Math.max(ready,(i+piece.length)/64000)+clock()-a;
    if(live&&partial&&first===null)first=ready
 }
 const last=partial,a=clock();
 if(live){handle(api.tinyasr_session_finish(s));api.tinyasr_session_free(s)}
 else {api.tinyasr_file_finish(s);drain();api.tinyasr_file_free(s)}
 const hyp=render(words),end=clock(),used=process.cpuUsage(cpu);
 return {hyp,preFinish:live?last:null,elapsed:end-t,first,final:ready+end-a-buf.length/64000,cpu:(used.user+used.system)/1e6,rss:process.memoryUsage().rss,peak:process.resourceUsage().maxRSS*1024,error:null}
}
const fd=fs.openSync(dest('audio.f32'),'r');
const output=probe?null:fs.openSync(dest(stem+'.jsonl'),'wx');
for(const r of fs.readFileSync(dest('panel.jsonl'),'utf8').trim().split('\n').map(JSON.parse)){
 if((r.lang==='en'?'en':'hi')!==lang)continue;
 const x=Buffer.alloc(r.n*4);fs.readSync(fd,x,0,x.length,r.offset);
 if(hash(x)!==r.pcm)throw Error('PCM mismatch');
 let result;
 try{result=run(x)}catch(e){result={error:String(e)}}
 if(probe){console.log(result);break}
 fs.writeSync(output,JSON.stringify({uid:r.uid,mode,...result})+'\n')
}



