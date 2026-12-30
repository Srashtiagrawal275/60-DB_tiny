const fs=require('fs'),path=require('path'),os=require('os'),cp=require('child_process');
const temp=fs.mkdtempSync(path.join(os.tmpdir(),'v5-mic-check-'));
const input=path.join(temp,'input.wav');
const config=JSON.parse(fs.readFileSync(path.join(__dirname,'../reports/model2_v5_microphone_checkpoint_comparison/evaluation_config.json'),'utf8'));
cp.execFileSync(path.resolve('.venv310gpu/Scripts/python.exe'),['-B','-c','import soundfile as sf,sys;x,r=sf.read(sys.argv[1]);sf.write(sys.argv[2],x,r,subtype="PCM_16")',config.recordings[0].path,input]);
const url='http://127.0.0.1:65350/?v=4';
(async()=>{
const proc=cp.spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--no-first-run','--disable-background-networking','--user-data-dir='+fs.mkdtempSync(path.join(os.tmpdir(),'v5web-')),'--remote-debugging-pipe','--use-file-for-fake-audio-capture='+input,'--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream'],{stdio:['ignore','ignore','ignore','pipe','pipe'],windowsHide:true});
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


 await evaljs("(async()=>{for(let i=0;i<150&&$('mic').disabled;i++)await new Promise(r=>setTimeout(r,100))})()");
 for(let trial=0;trial<2;trial++){
 await evaljs("$('mic').click()");
 const live=await evaljs("(async()=>{const seen=new Set();for(let i=0;i<55;i++){await new Promise(r=>setTimeout(r,100));if(recording&&$('text').value.trim())seen.add($('text').value)}return [recording,seen.size,$('status').textContent]})()");
 console.log('Before Stop',live);
 if(!live?.[0]||live[1]<2)throw Error('No incremental output');
 await evaljs("$('mic').click()");
 const final=await evaljs("(async()=>{for(let n=0;n<150&&$('go').disabled;n++)await new Promise(r=>setTimeout(r,100));return [$('status').textContent,$('text').value]})()");
 console.log('After Stop',final[0]);
 if(!final[1])throw Error('No final');
 const replay=await evaljs("(async()=>{await $('go').onclick();for(let n=0;n<150&&$('go').disabled;n++)await new Promise(r=>setTimeout(r,100));return $('text').value})()");
 if(replay!==final[1])throw Error('Playback differs');
 console.log('Replay matched');
 }
 }catch(e){console.error(e);process.exitCode=1}finally{clearTimeout(timer);sid=undefined;send('Browser.close',{});setTimeout(()=>proc.kill(),1500);fs.unlinkSync(input)}
})();
