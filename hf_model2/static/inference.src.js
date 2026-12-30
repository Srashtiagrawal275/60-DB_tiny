ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
const status=text=>postMessage({status:text});
let meta,encoder,decoder,joiner;
async function load(){
  status('Loading Model 2 · about 77 MB on first use');
  const get=async path=>{const r=await fetch(path);if(!r.ok)throw Error(path+' unavailable ('+r.status+')');return r};
  meta=await (await get('metadata.json')).json();
  const session=async name=>ort.InferenceSession.create(new Uint8Array(await (await get(name+'.onnx')).arrayBuffer()),{executionProviders:['wasm']});
  encoder=await session('encoder');
  decoder=await session('decoder');
  joiner=await session('joiner');
}
const f32=(x,dims)=>new ort.Tensor('float32',x,dims);
const i64=(x,dims)=>new ort.Tensor('int64',BigInt64Array.from(x,BigInt),dims);
const rev=Array.from({length:512},(_,i)=>parseInt(i.toString(2).padStart(9,'0').split('').reverse().join(''),2));
const cos=rev.map((_,i)=>Math.cos(-2*Math.PI*i/512)),sin=rev.map((_,i)=>Math.sin(-2*Math.PI*i/512));
function features(samples,frames){
  const out=new Float32Array(frames*80),re=new Float64Array(512),im=new Float64Array(512);
  for(let h=0;h<frames;h++){
    re.fill(0);im.fill(0);
    for(let j=0;j<400;j++)re[rev[j]]=(samples[h*160+j]||0)*meta.win[j];
    for(let w=1;w<512;w*=2){
      for(let a=0;a<512;a+=2*w)for(let j=0;j<w;j++){
        const k=j*256/w,i=a+j,b=i+w;
        const x=re[b]*cos[k]-im[b]*sin[k],y=re[b]*sin[k]+im[b]*cos[k];
        re[b]=re[i]-x;im[b]=im[i]-y;re[i]+=x;im[i]+=y;
      }
    }
    for(let j=0;j<=256;j++)re[j]=re[j]*re[j]+im[j]*im[j];
    for(let m=0;m<80;m++){
      let p=0;
      for(const [k,v] of meta.fb[m])p+=re[k]*v;
      out[h*80+m]=Math.log(p+1e-6);
    }
  }
  return out;
}
async function createSession(){
  let st=meta.states.map((shape,i)=>i===meta.states.length-1?i64([0],shape):f32(new Float32Array(shape.reduce((a,b)=>a*b,1)),shape));
  const ctx=[-1,-1,-1,-1,-1,-1,-1,0];
  const predict=async()=>(await decoder.run({i0:i64(ctx,[1,8])})).o0;
  let dec=await predict(),text='';
  async function step(samples,valid){
    const feeds={valid:i64([valid],[1]),i0:f32(features(samples,45),[1,45,80])};
    st.forEach((v,i)=>feeds['i'+(i+1)]=v);
    const res=await encoder.run(feeds);
    st=st.map((v,i)=>res['o'+(i+1)]);
    const count=Math.ceil(Math.min(valid,16)/2);
    if(res.o0.dims[1]!==count)throw Error('Encoder output length mismatch');
    for(let t=0;t<count;t++){
      const enc=f32(res.o0.data.subarray(t*256,(t+1)*256),[1,256]);
      for(let j=0;j<5;j++){
        const logits=(await joiner.run({i0:enc,i1:dec})).o0.data;
        let id=0;
        for(let k=1;k<logits.length;k++)if(logits[k]>logits[id])id=k;
        if(id===0)break;
        text+=meta.tokens[id];ctx.shift();ctx.push(id);dec=await predict();
      }
    }

    postMessage({partial:text});
  }
  // A 45-frame window consumes 7440 samples and advances 32 frames.
  let tail=new Float32Array(0),processed=0;
  return async (samples,final)=>{
    const pcm=new Float32Array(tail.length+samples.length);
    pcm.set(tail);pcm.set(samples,tail.length);
    let pos=0;
    while(pcm.length-pos>=7440){
      await step(pcm.subarray(pos,pos+7440),19);
      pos+=5120;
      if(final)postMessage({progress:pos/pcm.length});
    }
    processed+=pos;
    tail=pcm.slice(pos);
    if(final){
      const frames=1+Math.floor((tail.length-400)/160);
      // Pass the real convolution length, including any right context.
      // 17 or 18 frames need a second block after advancing 32 feature hops.
      const valid=Math.max(0,Math.floor((frames-7)/2));
      for(let t=0;t<valid;t+=16)await step(tail.subarray(t*320),valid-t);
      return {result:text.trim(),seconds:(processed+tail.length)/16000};
    }
  };
}
let queue=Promise.resolve(),push,start;
async function handle(data){
  if(data.type==='load'){await load(data.assets);return}
  if(data.type==='begin'||data.type==='file'){
    start=performance.now();push=await createSession();
    if(data.type==='begin')return;
  }
  const final=data.type==='end'||data.type==='file';
  const result=await push(data.samples||new Float32Array(0),final);
  if(final){
    push=null;
    postMessage({...result,elapsed:(performance.now()-start)/1000,live:data.type==='end'});
  }
}
onmessage=({data})=>{
  queue=queue.then(()=>handle(data)).catch(e=>postMessage({error:String(e.message||e).slice(0,280)}));
};
