from pathlib import Path
p=Path(__file__).resolve().parent/'static'
def read(f):return (p/f).read_text(encoding='utf-8-sig')
def write(f,s):(p/f).write_text(s,encoding='utf8')
source=read('worker.js')
if source.startswith('importScripts'):
    write('inference.src.js',source[source.index('ort.env.wasm.numThreads'):])
source=read('inference.src.js')
source=source[:source.index('async function load()')]+"""async function load(assets){
  if(!assets)throw Error('Please reload this page to initialize the model.');
  ort.env.wasm.wasmBinary=new Uint8Array(assets.wasm);
  meta=assets.meta;
  const session=buffer=>ort.InferenceSession.create(new Uint8Array(buffer),{executionProviders:['wasm']});
  encoder=await session(assets.encoder);
  decoder=await session(assets.decoder);
  joiner=await session(assets.joiner);
  postMessage({ready:true});
}
"""+source[source.index('const f32='):]
source=source.replace('await load();','await load(data.assets);').replace('await infer(data);','await infer(data.samples);')
glue=read('ort-wasm-simd-threaded.mjs').split('export default ortWasmThreaded;')[0].replace('import.meta.url','self.location.href')
runtime=read('ort.wasm.min.js').split('//# sourceMappingURL')[0]
loader='(await import(/*webpackIgnore:true*/e)).default'
assert runtime.count(loader)==1
runtime=runtime.replace(loader,'ortWasmThreaded')
write('worker.js','// Bundled ONNX Runtime Web 1.22.0. Single-threaded worker. See ORT-LICENSE.txt.\n'+glue+'\n'+runtime+'\n'+source)
