const fs=require('fs'),path=require('path');
const cases=[];
function prepare(input,examples){
  const chunks=[];
  let pos=0,seed=527;
  for(const snr of ['original','10dB']){
    for(const d of examples.filter(x=>x.file.endsWith('01.wav'))){
      const wav=Buffer.from(d.wav,'base64');
      if(wav.toString('ascii',36,40)!=='data'||wav.readUInt32LE(24)!==16000)throw Error('Invalid WAV');
      const x=new Int16Array(wav.buffer,wav.byteOffset+44,(wav.length-44)/2);
      const rms=Math.sqrt(x.reduce((a,b)=>a+b*b,0)/x.length);
      const y=new Float64Array(x.length+24000);
      y.set(x,12000);
      let peak=32768;
      for(let i=0;i<y.length;i++){
        if(snr==='10dB'){
          let z=-6;
          for(let j=0;j<12;j++){
            seed=(Math.imul(seed,1664525)+1013904223)>>>0;
            z+=seed/4294967296;
          }
          y[i]+=z*rms/Math.sqrt(10);
        }
        peak=Math.max(peak,Math.abs(y[i]));
      }
      chunks.push(Buffer.from(Int16Array.from(y,v=>Math.round(v*32767/peak)).buffer));
      cases.push({snr,file:d.file,ref:d.reference,start:pos,end:pos+y.length});
      pos+=y.length;
    }
  }
  const header=Buffer.from(examples[0].wav,'base64').subarray(0,44);
  header.writeUInt32LE(pos*2+36,4);header.writeUInt32LE(pos*2,40);
  fs.writeFileSync(input,Buffer.concat([header,...chunks,Buffer.alloc(0)]));
}
function score(ref,hyp){
  const a=ref.trim().split(/\s+/),b=hyp.trim().split(/\s+/).filter(Boolean);
  let prev=Array.from({length:b.length+1},(_,i)=>i);
  for(const v of a){
    const row=[prev[0]+1];
    b.forEach((w,i)=>row.push(Math.min(prev[i+1]+1,row[i]+1,prev[i]+(v!==w))));
    prev=row;
  }
  return {words:a.length,errors:prev[b.length]};
}
async function test(evaljs){
  const rows=[];
  for(const mode of ['raw','noise','default']){
    const result=await evaljs(`(async()=>{
      const segments=${JSON.stringify(cases)};
      $('mode').value='${mode}';
      const ac=new AudioContext({sampleRate:16000});
      await ac.resume();
      await ac.audioWorklet.addModule('./capture.js?v=7');
      await openInput();
      const src=ac.createMediaStreamSource(stream);
      const mic=new AudioWorkletNode(ac,'v5-capture');
      const pcm=new Float32Array(segments.at(-1).end);
      const settings=stream.getAudioTracks()[0].getSettings();
      let pos=0,gaps=0;
      await new Promise(resolve=>{
        mic.port.onmessage=({data})=>{
          if(data.gap){gaps+=data.gap;return}
          const n=Math.min(data.length,pcm.length-pos);
          pcm.set(data.subarray(0,n),pos);pos+=n;
          if(pos===pcm.length)resolve();
        };
        src.connect(mic);mic.connect(ac.destination);
      });
      mic.port.onmessage=null;stream.getTracks().forEach(t=>t.stop());
      src.disconnect();mic.disconnect();await ac.close();
      const texts=[];
      for(const seg of segments){
        const text=await new Promise(resolve=>{
          const old=worker.onmessage;
          worker.onmessage=({data})=>{
            if('result' in data||data.error){worker.onmessage=old;resolve(data.result)}
          };
          worker.postMessage({type:'file',samples:pcm.slice(seg.start,seg.end)});
        });
        texts.push(text);
      }
      return {texts,gaps,flags:[settings.noiseSuppression,settings.autoGainControl,settings.echoCancellation]};
    })()`);
    if(!result||result.gaps||result.texts.some(t=>typeof t!=='string'))throw Error('Incomplete capture');
    cases.forEach(({snr,file,ref},i)=>rows.push({mode,flags:result.flags,snr,file,...score(ref,result.texts[i])}));
    console.log(mode,result.flags,rows.slice(-6).map(x=>x.errors));
  }
  fs.writeFileSync(path.join(__dirname,'../reports/v5_noise/mic_modes.json'),JSON.stringify(rows,null,2));
}
module.exports={prepare,test};
