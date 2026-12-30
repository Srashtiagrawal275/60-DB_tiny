const fs=require('fs'),path=require('path'),os=require('os'),cp=require('child_process'),http=require('http');
const folder=path.join(__dirname,'static');
const config=JSON.parse(fs.readFileSync(path.join(__dirname,'../reports/model2_v5_microphone_checkpoint_comparison/evaluation_config.json'),'utf8'));
const blobs=config.recordings;
const server=http.createServer((req,res)=>{
 const n=req.url.slice(1).split("?")[0]||'index.html';
 if(!/^[a-zA-Z0-9._-]+$/.test(n)){res.writeHead(404).end();return}
 const file=n.startsWith('test-')?blobs[Number(n.slice(5))]?.path:path.join(folder,n);
 if(!file||!fs.existsSync(file)){res.writeHead(404).end();return}
 const type={'.js':'text/javascript','.mjs':'text/javascript','.wasm':'application/wasm','.html':'text/html','.json':'application/json','.wav':'audio/wav'};
 res.writeHead(200,{'Content-Type':type[path.extname(file)]||'application/octet-stream','Cache-Control':'no-store'});
 fs.createReadStream(file).pipe(res)
});
server.listen(0,'127.0.0.1',async()=>{
 const url='http://127.0.0.1:'+server.address().port;
 const proc=cp.spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--no-first-run','--disable-background-networking','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'v5web-')),'--remote-debugging-pipe','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'],{stdio:['ignore','ignore','ignore','pipe','pipe'],windowsHide:true});
 let id=0,buffer='',pending={},sid;
 proc.stdio[4].on('data',b=>{buffer+=b.toString();let j;while((j=buffer.indexOf('\0'))>=0){let x=JSON.parse(buffer.slice(0,j));buffer=buffer.slice(j+1);if(x.id&&pending[x.id]){pending[x.id](x.result);delete pending[x.id]}}});
 function send(method,params={},sessionId=sid){return new Promise(resolve=>{pending[++id]=resolve;proc.stdio[3].write(JSON.stringify({method,params,sessionId,id})+'\0')})}
 const timer=setTimeout(()=>{console.error('timeout');proc.kill();process.exit(1)},160000);
 try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 sid=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId;
 await send('Page.navigate',{url});
 const evaljs=async expression=>(await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true})).result.value;
 await new Promise(r=>setTimeout(r,900));
 const test=async i=>await evaljs(`(async()=>{setClip(await (await fetch('/test-${i}')).blob());await $('go').onclick();for(let n=0;n<600 && $('go').disabled;n++)await new Promise(r=>setTimeout(r,100));return [$('status').textContent,$('text').value]})()`);
 let results=[];
 for(let i=0;i<blobs.length;i++){
    const v=await test(i);console.log(i,v?.[0]);if(!v?.[0]?.startsWith('Done'))throw Error('browser failed');
    results.push(v[1])
 }
 if(JSON.stringify(results)!==fs.readFileSync(path.join(__dirname,'browser-results.json'),'utf8'))throw Error('prediction mismatch');console.log('All 14 predictions match');
 console.log(await evaljs(`(async()=>{await $('mic').onclick();await new Promise(r=>setTimeout(r,1300));await $('mic').onclick();await new Promise(r=>setTimeout(r,400));return [$('status').textContent,clip?.size]})()`));
 }catch(e){console.error(e);process.exitCode=1}finally{clearTimeout(timer);server.close();sid=undefined;send('Browser.close',{});setTimeout(()=>proc.kill(),1500)}
});


