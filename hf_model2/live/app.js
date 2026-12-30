const $=id=>document.getElementById(id),status=t=>$('status').textContent=t;
let url,clip,worker,peak=0;
async function devices(){
  const old=$('device').value;
  const list=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='audioinput'&&d.deviceId&&!['default','communications'].includes(d.deviceId));
  $('device').replaceChildren(new Option('System default',''),...list.map((d,i)=>new Option(d.label||'Input '+(i+1),d.deviceId)));
  if(list.some(d=>d.deviceId===old))$('device').value=old;
  return list;
}
async function openInput(){
  const mode=$('mode').value;
  const manual=$('device').value;
  const open=id=>navigator.mediaDevices.getUserMedia({audio:{
    ...(id?{deviceId:{exact:id}}:{}),channelCount:{ideal:1},
    ...(mode==='default'?{}:{
      echoCancellation:mode==='echo',noiseSuppression:mode==='noise',autoGainControl:mode==='gain'
    })
  }});
  stream=await open(manual);
  await devices();
  $('activeInput').textContent=stream.getAudioTracks()[0].label||'Default microphone';
}
devices().catch(()=>{});
const cacheName='60db-v5-fp32-bc27db34';
const specs=[["meta", "metadata.json", 23628, "0d695ac32e7d8469aadcd6a2c3e8923e6ab392d2cc53ea8160a1f5d64e75e1b6"], ["wasm", "ort-wasm-simd-threaded.wasm", 11210254, "71aef04959c5c1b6de461b6538e2058e306610034a85aad2742d0c7fd4533fe4"], ["encoder", "encoder.onnx", 66057584, "c6ff9ae21140b21849a84fb20846d71eb6d9c8bb799c81e4a4d0a8daabeb9b1f"], ["decoder", "decoder.onnx", 401373, "0e4ee934d621c1d8429fc105c52e90de26d446c639053d0db46526f79c2bb1c4"], ["joiner", "joiner.onnx", 104222, "626da9e346e6d4c1049bd91fa4516b3b827c3416559ec35bc6f69d3d0f024e4a"]];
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
function busy(on){
  for(const b of buttons)b.disabled=on;
  for(const k of ['mic','upload','clear','device','mode'])$(k).disabled=on;
  $('go').disabled=on||!clip;
  $('progress').hidden=!on;
  $('progress').removeAttribute('value');
}
function reset(){
  stats=null;
  $('diagnostics').textContent='Record a clip to inspect browser settings and timing.';
  if(url)URL.revokeObjectURL(url);
  $('audio').removeAttribute('src');$('audio').load();
  $('text').value='';$('copy').disabled=true;$('file').value='';
  $('signal').textContent='Microphone idle';$('text').placeholder='Words will appear here as you speak.';
  $('fileName').textContent='Waiting for audio';clip=null;url=null;busy(false);status('Ready for a recording');
}
function setClip(blob){
  reset();
  if(!blob.size||blob.size>50*1024*1024){status('Choose a nonempty audio file smaller than 50 MB.');return}
  clip=blob;url=URL.createObjectURL(blob);$('audio').src=url;
  $('fileName').textContent=blob.name||'Microphone recording';
  $('go').disabled=false;status('Ready to transcribe');
}
$('clear').onclick=reset;
$('upload').onclick=()=>$('file').click();
$('file').onchange=e=>{if(e.target.files[0])setClip(e.target.files[0])};
let context,node,source,stream,recording=false,closing=false,blocks=[],samples=0,watchdog,guard;
let stats;
function showStats(){
  const s=stats, a=s.settings;
  const flag=v=>v===undefined?'unknown':v?'on':'off';
  $('diagnostics').textContent=[
    'Requested: '+s.mode+' · Track: '+(a.sampleRate??'?')+' Hz → 16000 Hz',
    'Suppression '+flag(a.noiseSuppression)+' · Gain '+flag(a.autoGainControl)+' · Echo '+flag(a.echoCancellation),
    'Full-scale samples: '+s.clipped+' · Worklet gap frames: '+s.gaps+' · Stalls: '+s.stalls,
    'First words: '+(s.first??'—')+' ms · Stop to final: '+(s.final??'—')+' ms',
    'Max pending audio at partial: '+(s.pending??'—')+' ms · '+s.state
  ].join('\n');
}
function release(){
  clearTimeout(watchdog);clearInterval(guard);
  stream?.getTracks().forEach(t=>t.stop());stream=null;
  if(node){node.port.onmessage=null;node.disconnect();node.port.close();node=null}
  source?.disconnect();source=null;
  context?.close().catch(()=>{});context=null;
  recording=closing=false;
  $('mic').classList.remove('live');$('mic').textContent='● Record';
  $('level').value=0;
}
function playback(){
  const bytes=new ArrayBuffer(44+samples*2),v=new DataView(bytes);
  function str(i,t){for(let j=0;j<t.length;j++)v.setUint8(i+j,t.charCodeAt(j))}
  str(0,'RIFF');v.setUint32(4,36+samples*2,true);str(8,'WAVEfmt ');
  v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);
  v.setUint32(24,16000,true);v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);
  str(36,'data');v.setUint32(40,2*samples,true);
  let pos=44;
  for(const chunk of blocks)for(const x of chunk){
    v.setInt16(pos,Math.max(-32768,Math.min(32767,Math.round(x*32768))),true);pos+=2;
  }
  clip=new Blob([bytes],{type:'audio/wav'});url=URL.createObjectURL(clip);$('audio').src=url;
  blocks=[];
}
function finish(){
  if(!recording)return;
  stats.stop??=performance.now();
  release();playback();
  $('fileName').textContent='Microphone recording · '+(samples/16000).toFixed(1)+' s';
  $('signal').textContent=peak?'Peak '+(20*Math.log10(peak)).toFixed(1)+' dBFS':'Silent recording';
  status('Finishing transcript…');
  worker.postMessage({type:'end'});
}
function stop(){
  if(!recording||closing)return;
  stats.stop=performance.now();
  closing=true;$('mic').disabled=true;
  node.port.postMessage('flush');watchdog=setTimeout(()=>{stats.state='Flush timeout';finish()},500);
}
function receive({data:x}){
  if(!recording)return;
  if(!x){stats.state='Flushed';finish();return}
  if(x.gap){stats.gaps+=x.gap;return}
  blocks.push(x);samples+=x.length;
  let power=0;
  for(const v of x){if(Math.abs(v)>=1)stats.clipped++;peak=Math.max(peak,Math.abs(v));power+=v*v}
  const db=10*Math.log10(power/x.length+1e-12);
  $('level').value=Math.max(0,db+60);
  $('signal').textContent=stream.getAudioTracks()[0].muted?'Input muted by system':db<-90?'No signal':Math.round(db)+' dBFS · '+(db<-55?'Quiet':'Receiving audio');
  if(samples>=24000&&peak<0.0001)status('No microphone signal. Check the mute key or stop and choose another input.');
  $('fileName').textContent='Live · '+(samples/16000).toFixed(1)+' s';
  worker.postMessage({type:'audio',samples:x});
  if(samples>=16000*60)stop();
}
$('mic').onclick=async()=>{
  if(recording){stop();return}
  try{
    busy(true);$('audio').pause();
    context=new AudioContext({sampleRate:16000});await context.resume();
    await context.audioWorklet.addModule('./capture.js?v=7');
    await openInput();
    await context.resume();
    source=context.createMediaStreamSource(stream);
    node=new AudioWorkletNode(context,'v5-capture');
    reset();busy(true);$('progress').hidden=true;
    blocks=[];samples=peak=0;recording=true;
    stats={settings:stream.getAudioTracks()[0].getSettings(),mode:$('mode').value,
      start:performance.now(),clipped:0,gaps:0,stalls:0,partials:0,state:'Recording'};
    showStats();
    worker.postMessage({type:'begin'});
    node.port.onmessage=receive;
    node.onprocessorerror=()=>{if(recording){stats.state='Processor error';finish()}};
    stream.getAudioTracks()[0].onended=stop;
    source.connect(node);node.connect(context.destination);
    let last=-1;
    guard=setInterval(()=>{
      if(samples===last&&!closing){
        stats.stalls++;
        if(context.state==='suspended')context.resume().catch(()=>{});
        status('Audio stream paused. Check microphone access or select another input.');
      }
      last=samples;
    },1500);
    $('mic').disabled=false;$('mic').classList.add('live');$('mic').textContent='■ Stop';
    $('text').placeholder='Listening…';status('Listening · speak now');
  }catch(e){release();busy(false);devices().catch(()=>{});status('Could not start microphone. '+e.message)}
};
function fail(msg){
  release();worker?.terminate();worker=null;busy(true);$('progress').hidden=true;
  status(msg+' Reload the page to retry.');
}
async function init(){
  busy(true);
  try{
    const assets=await fetchAssets();
    worker=new Worker('./worker.js?v=8');
    worker.onerror=e=>fail('Model could not start. '+(e.message||''));
    worker.onmessage=({data:d})=>{
      if(d.ready){busy(false);status('Ready · press Record to start live transcription');return}
      if(d.error){fail('Model error. '+d.error);return}
      if('progress' in d)$('progress').value=d.progress;
      if('partial' in d){
        if(stats && stats.final===undefined){
          if(d.partial)stats.first??=Math.round(performance.now()-stats.start);
          // Each full step consumes 320 ms with 145 ms of lookahead.
          if(recording)stats.pending=Math.max(stats.pending??0,Math.round(samples/16-320*(++stats.partials)-145));
        }
        $('text').value=d.partial;$('text').scrollTop=$('text').scrollHeight;
        if(recording&&d.partial)status('Live · updating as you speak');
      }
      if('result' in d){
        if(d.live && stats){
          stats.final=Math.round(performance.now()-stats.stop);
          if(Math.round(d.seconds*16000)!==samples)stats.state='Sample count mismatch';
          showStats();
        }
        busy(false);$('text').value=d.result;$('copy').disabled=!d.result;
        if(!d.result)$('text').placeholder='No words detected. Play the recording to check the sound.';
        status(d.result?'Done · '+(d.live?d.seconds.toFixed(1)+' s recorded':d.elapsed.toFixed(2)+' s processing')+' · '+d.result.split(/\s+/).length+' words':peak<0.01?'Very low volume. Check the selected microphone.':'No words detected. Try a longer phrase.');
      }
    };
    worker.postMessage({type:'load',assets},[assets.encoder,assets.decoder,assets.joiner,assets.wasm]);
  }catch(e){fail(e.message)}
}
init();
window.addEventListener('pagehide',release);
$('go').onclick=async()=>{
  if(!clip)return;
  $('audio').pause();busy(true);status('Reading audio…');$('text').value='';$('copy').disabled=true;
  try{
    const ac=new OfflineAudioContext(1,16000,16000);
    const decoded=await ac.decodeAudioData(await clip.arrayBuffer());
    if(decoded.duration<0.25||decoded.duration>60.1){busy(false);status('Choose a clip between 0.25 and 60 seconds.');return}
    const x=new Float32Array(decoded.length);
    for(let c=0;c<decoded.numberOfChannels;c++){
      const ch=decoded.getChannelData(c);
      for(let i=0;i<x.length;i++)x[i]+=ch[i]/decoded.numberOfChannels;
    }
    peak=0;
    for(const v of x)peak=Math.max(peak,Math.abs(v));
    $('signal').textContent=decoded.duration.toFixed(1)+' s · '+(peak>0?'Peak '+(20*Math.log10(peak)).toFixed(1)+' dBFS':'Silent recording');
    if(!peak){busy(false);status('The recording is silent. Select a different input and record again.');return}
    status('Transcribing file…');
    worker.postMessage({type:'file',samples:x},[x.buffer]);
  }catch(e){fail(e.name==='EncodingError'?'Unable to read the recording. Try a standard WAV file.':e.message)}
};
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText($('text').value);status('Transcript copied')}
  catch{$('text').select();status('Text selected. Use your device’s copy command.')}
};
