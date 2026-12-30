const fs=require('fs'),path=require('path'),os=require('os'),cp=require('child_process'),http=require('http');
const folder=path.join(__dirname,'live');
const config=JSON.parse(fs.readFileSync(path.join(__dirname,'../reports/model2_v5_microphone_checkpoint_comparison/evaluation_config.json'),'utf8'));
const blobs=config.recordings;
let reads=0;const server=http.createServer((req,res)=>{
 const n=req.url.slice(1).split("?")[0]||'index.html';
 if(!/^[a-zA-Z0-9._-]+$/.test(n)){res.writeHead(404).end();return}
 if(/onnx$|wasm$|metadata.json$/.test(n)){reads++;if(reads>5){res.writeHead(503).end();return}}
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

 for(let round=0;round<2;round++){
  if(round){await send('Page.reload',{ignoreCache:true});await new Promise(r=>setTimeout(r,800))}
  const ready=await evaljs("(async()=>{for(let i=0;i<150&&$('mic').disabled;i++)await new Promise(r=>setTimeout(r,100));return [$('cache').textContent,$('status').textContent]})()");
  console.log(ready,reads);
  if(reads!==5||!ready[1].startsWith('Ready'))throw Error('Cache failed');
  for(let i=0;i<3;i++){
    const result=await evaljs(`(async()=>{buttons[${i}].click();for(let i=0;i<120&&$('go').disabled;i++)await new Promise(r=>setTimeout(r,100));return [$('text').value.length,$('status').textContent]})()`);
    console.log(i,result);if(!result[0]||!result[1].startsWith('Done'))throw Error('sample failed')
  }
 }
 }catch(e){console.error(e);process.exitCode=1}finally{clearTimeout(timer);server.close();sid=undefined;send('Browser.close',{});setTimeout(()=>proc.kill(),1500)}
});


