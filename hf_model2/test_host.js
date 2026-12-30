const fs=require('fs'),os=require('os'),path=require('path'),cp=require('child_process');
const site='https://60db-ai-model-2-v5-stt.static.hf.space';
const token=fs.readFileSync(path.join(__dirname,'../.env'),'utf8').match(/^60db_HF_TOKEN\s*=\s*["']?(hf_[a-zA-Z0-9]+)/m)[1];
const allowed=['/','/index.html','/app.js','/worker.js','/metadata.json','/encoder.onnx','/decoder.onnx','/joiner.onnx','/ort-wasm-simd-threaded.wasm'];
const proc=cp.spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--no-first-run','--disable-background-networking','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'v5host-')),'--remote-debugging-pipe','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'],{stdio:['ignore','ignore','ignore','pipe','pipe'],windowsHide:true});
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
 await send('Page.navigate',{url:site+'/'});
 for(let i=0;i<60;i++){if(await evaluate("typeof setClip==='function'"))break;await wait(500)}
 if(!await evaluate("document.querySelector('script[src*=\u0022app.js?v=2\u0022]')!==null"))throw Error('new build missing');
 await evaluate("document.querySelector('#mic').click()");
 await wait(2300);
 await evaluate("document.querySelector('#mic').click()");
 await wait(800);
 if(!await evaluate("!!clip"))throw Error('fake mic failed');
 await evaluate("$('go').click()");
 let prior;
 for(let i=0;i<1200;i++){
   await wait(1000);const [msg,done]=await evaluate("[$('status').textContent,!$('go').disabled]");
   if(msg!==prior)console.log(msg.replaceAll(token,'[redacted]').split('https:')[0].slice(0,140));prior=msg;
   if(done){if(!/^(Done|No words detected)/.test(msg))throw Error('hosted inference failed');console.log('Hosted inference passed');return}
 }
 throw Error('timeout')
}catch(e){console.error(e.message.replaceAll(token,'[redacted]').slice(0,120));process.exitCode=1}
finally{clearTimeout(timer);sid=undefined;send('Browser.close');setTimeout(()=>proc.kill(),1500)}
})();

