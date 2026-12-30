const fs=require('fs'),path=require('path'),os=require('os'),cp=require('child_process');
const temp=fs.mkdtempSync(path.join(os.tmpdir(),'v5-mic-check-'));
const input=path.join(temp,'input.wav');
const examples=JSON.parse(fs.readFileSync(path.join(__dirname,'examples.json'),'utf8'));
const noise=process.argv.includes('--noise')?require('./noise_capture'):null;
if(noise)noise.prepare(input,examples);
else fs.writeFileSync(input,Buffer.from(examples[0].wav,'base64'));
const folder=path.join(__dirname,'live');
const server=require('http').createServer((req,res)=>{
 const n=req.url.slice(1).split('?')[0]||'index.html';
 if(n==='fixtures.json'){res.end(JSON.stringify(examples));return}
 if(!/^[a-zA-Z0-9_-]+[.][a-zA-Z0-9]+$/.test(n)||!fs.existsSync(path.join(folder,n))){res.writeHead(404).end();return}
 const mime={'.js':'text/javascript','.html':'text/html','.wasm':'application/wasm'};
 res.setHeader('Content-Type',mime[path.extname(n)]||'application/octet-stream');
 fs.createReadStream(path.join(folder,n)).pipe(res);
});
server.listen(0,'127.0.0.1',async()=>{
const url='http://127.0.0.1:'+server.address().port;
const proc=cp.spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--no-first-run','--disable-background-networking','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'v5web-')),'--remote-debugging-pipe','--use-file-for-fake-audio-capture='+input,'--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'],{stdio:['ignore','ignore','ignore','pipe','pipe'],windowsHide:true});
 proc.on('exit',code=>{if(code && sid!==null){console.error('Chrome exited',code);process.exit(1)}});
 let id=0,buffer='',pending={},sid;
 proc.stdio[4].on('data',b=>{buffer+=b.toString();let j;while((j=buffer.indexOf('\0'))>=0){let x=JSON.parse(buffer.slice(0,j));buffer=buffer.slice(j+1);if(x.id&&pending[x.id]){pending[x.id](x.result);delete pending[x.id]}}});
 function send(method,params={},sessionId=sid){return new Promise(resolve=>{pending[++id]=resolve;proc.stdio[3].write(JSON.stringify({method,params,sessionId,id})+'\0')})}
 const timer=setTimeout(()=>{console.error('timeout');proc.kill();process.exit(1)},900000);
 try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 sid=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId;
 await send('Page.navigate',{url});
 const evaljs=async expression=>(await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true})).result.value;
 await new Promise(r=>setTimeout(r,900));


 await evaljs("(async()=>{for(let i=0;i<150&&$('mic').disabled;i++)await new Promise(r=>setTimeout(r,100))})()");
 console.log("Browser ready",await evaljs("$('status').textContent"));
 if(noise){await noise.test(evaljs);return}
 if(process.argv.includes('--panel')){
   const fixtures=cp.spawn(path.resolve('.venv310gpu/Scripts/python.exe'),[path.join(__dirname,'panel.py')],{windowsHide:true,stdio:['ignore','pipe','inherit']});
   const rows=[];
   for await(const line of require('readline').createInterface({input:fixtures.stdout})){
     const [i,expected,pcm]=JSON.parse(line);
     const result=await evaljs(`(async()=>{
       const bytes=Uint8Array.from(atob('${pcm}'),c=>c.charCodeAt(0));
       const x=Float32Array.from(new Int16Array(bytes.buffer),v=>v/32768);
       return new Promise(resolve=>{
         const old=worker.onmessage;
         worker.onmessage=({data})=>{
           if(data.error||'result' in data){
             worker.onmessage=old;
             resolve([data.result===${JSON.stringify(expected)},data.elapsed,data.seconds,data.error]);
           }
         };
         worker.postMessage({type:'begin'});
         for(let j=0;j<x.length;j+=5120)worker.postMessage({type:'audio',samples:x.slice(j,j+5120)});
         worker.postMessage({type:'end'});
       });
     })()`);
     if(!result||result[3])throw Error('Panel error at '+i+': '+result);
     rows.push([i,...result.slice(0,3)]);
     if(rows.length%25===0)console.log(rows.length,'tested, mismatches',rows.filter(r=>!r[1]).length);
   }
   if(rows.length!==300)throw Error('Incomplete panel');
   fs.writeFileSync(path.join(__dirname,'../reports/v5_noise/browser_panel.json'),JSON.stringify(rows));
   if(rows.some(r=>!r[1]))throw Error('Panel mismatch');
   if(!process.argv.includes('--full'))return;
 }
 const results=await evaljs(`(async()=>{
 const fixtures=await (await fetch('/fixtures.json')).json();
 const ac=new OfflineAudioContext(1,16000,16000);
 const out=[];
 for(const f of fixtures){
   const buf=Uint8Array.from(atob(f.wav),c=>c.charCodeAt(0));
   const x=(await ac.decodeAudioData(buf.buffer)).getChannelData(0);
   const run=async(size)=>new Promise(resolve=>{
     const w=worker,old=w.onmessage;
     w.onmessage=({data})=>{if('result' in data||data.error){w.onmessage=old;resolve(data.result)}};
     if(!size)w.postMessage({type:'file',samples:x});
     else{
       w.postMessage({type:'begin'});
       for(let i=0;i<x.length;i+=size)w.postMessage({type:'audio',samples:x.slice(i,i+size)});
       w.postMessage({type:'end'});
     }
   });
   const file=await run(0);
   out.push([f.file,file===f.output.trim(),file===await run(512),file===await run(1901), file===f.output.trim()?null:file]);
 }
 return out;
})()`);
console.log(results);
if(!results||results.some(r=>!r[1]||!r[2]||!r[3]))throw Error('Transcript mismatch');
if(process.argv.includes('--parity'))return;
for(const mode of ['raw','default','noise','gain','echo']){
 await evaljs("$('mode').value='"+mode+"'");
 await evaljs("$('mic').click()");
 const live=await evaljs("(async()=>{const seen=new Set();for(let i=0;i<55;i++){await new Promise(r=>setTimeout(r,100));if(recording&&$('text').value.trim())seen.add($('text').value)}return [recording,seen.size,$('status').textContent]})()");
 console.log('Before Stop',live);
 if(!live?.[0]||live[1]<2)throw Error('No incremental output');
 await evaljs("$('mic').click()");
 const final=await evaljs("(async()=>{for(let n=0;n<150&&$('go').disabled;n++)await new Promise(r=>setTimeout(r,100));return [$('status').textContent,$('text').value]})()");
 const stats=await evaljs('stats');
 console.log(mode,stats.settings.noiseSuppression,stats.settings.autoGainControl,stats.settings.echoCancellation,stats.first,stats.final,stats.pending,stats.clipped,stats.state);
 if(stats.state!=='Flushed'||stats.gaps||stats.stalls||stats.mode!==mode)throw Error('Capture integrity');
 if(!final[1])throw Error('No final');
 const replay=await evaljs("(async()=>{await $('go').onclick();for(let n=0;n<150&&$('go').disabled;n++)await new Promise(r=>setTimeout(r,100));return $('text').value})()");
 if(replay!==final[1])throw Error('Playback differs');
 console.log('Replay matched');
 }
 }catch(e){console.error(e);process.exitCode=1}finally{clearTimeout(timer);sid=null;send('Browser.close',{},undefined);setTimeout(()=>proc.kill(),1500);server.close();fs.unlinkSync(input)}
});
