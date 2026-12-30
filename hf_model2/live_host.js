const fs=require('fs'),os=require('os'),path=require('path'),cp=require('child_process');
const site='https://60db-ai-model-2-v5-live.static.hf.space';
const token=fs.readFileSync(path.join(__dirname,'../.env'),'utf8').match(/^60db_HF_TOKEN\s*=\s*["']?(hf_[a-zA-Z0-9]+)/m)[1];
const allowed=['/','/index.html','/app.js','/samples.js','/capture.js','/worker.js','/metadata.json','/encoder.onnx','/decoder.onnx','/joiner.onnx','/ort-wasm-simd-threaded.wasm'];
const proc=cp.spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--no-first-run','--disable-background-networking','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'v5host-')),'--remote-debugging-pipe'],{stdio:['ignore','ignore','ignore','pipe','pipe'],windowsHide:true});
let id=0,buffer='',pending={},sid;
function send(method,params={},sessionId=sid){return new Promise(resolve=>{pending[++id]=r=>resolve(r);proc.stdio[3].write(JSON.stringify({method,params,sessionId,id})+'\0')})}
function handle(x){
 if(x.id&&pending[x.id]){pending[x.id](x.result);delete pending[x.id]}
 if(x.method==='Fetch.requestPaused'){
  const {requestId,request}=x.params;const u=new URL(request.url);
  const params={requestId};
  if(u.origin===site&&allowed.includes(u.pathname)&&request.method==='GET'){
    params.headers=Object.entries(request.headers).filter(([k])=>k.toLowerCase()!=='authorization').map(([name,value])=>({name,value}));
    params.headers.push({name:'Authorization',value:'Bearer '+token});
  }
  send('Fetch.continueRequest',params)
 }
 if(x.method==='Network.responseReceived'){
   const r=x.params.response,u=new URL(r.url);
   if(u.origin===site)console.log(u.pathname,r.status,r.mimeType)
 }
 if(x.method==='Network.loadingFinished'&&x.params.encodedDataLength>40000)console.log('Received bytes',x.params.encodedDataLength);if(x.method==='Network.loadingFailed')console.log('network',x.params.errorText,x.params.corsErrorStatus?.corsError)
}
proc.stdio[4].on('data',b=>{buffer+=b.toString();let j;while((j=buffer.indexOf('\0'))>=0){let x=JSON.parse(buffer.slice(0,j));buffer=buffer.slice(j+1);handle(x)}});
const wait=n=>new Promise(r=>setTimeout(r,n));
(async()=>{
const timer=setTimeout(()=>{proc.kill();process.exit(1)},1300000);
try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'});
 sid=(await send('Target.attachToTarget',{targetId,flatten:true})).sessionId;
 await send('Network.enable');
 await send('Fetch.enable',{patterns:[{urlPattern:site+'/*',requestStage:'Request'}]});
 const evaluate=async expression=>(await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true,userGesture:true})).result.value;

 for(let round=0;round<2;round++){
  if(round)await send('Page.reload',{ignoreCache:true});
  else await send('Page.navigate',{url:site+'/'});
  await wait(1500);
  let previous,ready=false;
  for(let i=0;i<250;i++){
   const r=await evaluate("[document.getElementById('status')?.textContent,document.getElementById('cache')?.textContent]");
   if(r?.[0]?.includes('press Record')){console.log('ready',r[1]);ready=true;if(round&&!r[1].includes('no model download'))throw Error('Reload cache missed');break}
   if(r?.[0]?.includes('retry.')){console.log(r[0].slice(0,150));throw Error('Model initialization failed')}
   if(i%10===0)console.log(r||'Loading');
   previous=r?.[1];await wait(1000)
  }
  if(!ready)throw Error('Not ready');
  for(let i=0;i<3;i++){
    const result=await evaluate(`(async()=>{buttons[${i}].click();for(let i=0;i<120&&$('go').disabled;i++)await new Promise(r=>setTimeout(r,100));return [$('text').value.length,$('status').textContent]})()`);
    console.log(i,result);if(!result?.[0]||!result[1].startsWith('Done'))throw Error('sample failed')
  }
 }
 console.log('Live hosted test passed')
}catch(e){console.error(e.message.replaceAll(token,'[redacted]').slice(0,120));process.exitCode=1}
finally{clearTimeout(timer);sid=undefined;send('Browser.close');setTimeout(()=>proc.kill(),1500)}
})();



