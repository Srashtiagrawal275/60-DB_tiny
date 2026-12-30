const fs=require('fs'),path=require('path'),os=require('os'),cp=require('child_process'),http=require('http');
const folder=path.join(__dirname,'static');
(async()=>{
const url=require("url").pathToFileURL(path.join(__dirname,"../Testing-Audio/Listen.html")).href;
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

 for(let i=0;i<9;i++){
 const ok=await evaljs("(async()=>{let a=$('player');await a.play();a.pause();$('reveal').click();const valid=!$('answer').hidden&&$('hyp').textContent===rows[selected].output&&Math.abs(a.duration-rows[selected].seconds)<.01&&$('save').download===rows[selected].file;$('next').click();return valid})()");
 if(!ok)throw Error('clip '+i);
 }
 console.log('9 clips played, transcript and WAV links checked')
 }catch(e){console.error(e);process.exitCode=1}finally{clearTimeout(timer);sid=undefined;send('Browser.close',{});setTimeout(()=>proc.kill(),1500)}
})();


