class Capture extends AudioWorkletProcessor {
  constructor(){
    super();
    this.done=false;
    this.samples=new Float32Array(512);
    this.n=0;
    this.endFrame=null;
    this.port.onmessage=()=>{
      this.done=true;
      if(this.n)this.port.postMessage(this.samples.slice(0,this.n));
      this.port.postMessage(null);
    };
  }
  process(inputs){
    if(this.done)return false;
    const channels=inputs[0];
    if(!channels.length)return true;
    if(this.endFrame!==null && currentFrame>this.endFrame)
      this.port.postMessage({gap:currentFrame-this.endFrame});
    this.endFrame=currentFrame+channels[0].length;
    for(let i=0;i<channels[0].length;i++){
      let value=0;
      for(const channel of channels)value+=channel[i];
      this.samples[this.n++]=value/channels.length;
      if(this.n===this.samples.length){
        this.port.postMessage(this.samples,[this.samples.buffer]);
        this.samples=new Float32Array(512);this.n=0;
      }
    }
    return true;
  }
}
registerProcessor('v5-capture',Capture);
