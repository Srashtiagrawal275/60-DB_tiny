const assert=require('node:assert/strict');
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
let Capture;
const env={
  AudioWorkletProcessor:class {constructor(){this.port={}}},
  currentFrame:0, registerProcessor(name,C){Capture=C}
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'live/capture.js'),'utf8'),env);
for(const count of [0,1,3,4,5,41,7500]){
  const mic=new Capture(),packets=[];
  mic.port.postMessage=(data,transfer)=>packets.push(structuredClone(data,{transfer}));
  env.currentFrame=0;
  for(let i=0;i<count;i++){
    const a=new Float32Array(128).fill(i%16/16);
    mic.process([[a,new Float32Array(128)]]);
    env.currentFrame+=128;
  }
  mic.port.onmessage();
  assert.equal(packets.pop(),null);
  const result=Float32Array.from(packets.flatMap(x=>Array.from(x)));
  assert.equal(result.length,count*128);
  for(let i=0;i<result.length;i++)assert.equal(result[i],(Math.floor(i/128)%16)/32);
  assert.equal(mic.process([]),false);
}
const mic=new Capture(),events=[];
mic.port.postMessage=x=>events.push(x);
mic.process([[new Float32Array(128)]]);
env.currentFrame+=384;
mic.process([[new Float32Array(128)]]);
assert.equal(events[0].gap,256);
console.log('PASS: 7 lengths through 60 seconds, stereo mix, tail flush, gap detection');
