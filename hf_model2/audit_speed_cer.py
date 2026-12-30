"""Paired V5 CPU ONNX evaluation. Only aggregate counts and row indices leave memory."""
import csv,json,subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import compare_tail as c

root=Path(__file__).resolve().parents[1]/'reports'
def mix(x,seed,snr=10):
    noise=np.random.default_rng(seed).standard_normal(len(x))
    noise*=np.sqrt(np.mean(x*x)/np.mean(noise*noise))*10**(-snr/20)
    y=x+noise
    return (y/max(1,np.max(abs(y)))).astype('float32')

def setup():
    global audio,front,model
    audio=np.load(root/'model2_v5_averaged_qualification/dev_audio.npz')
    front=c.LogMel()
    c.silence=front(c.torch.zeros(1,400)).numpy()
    c.meta=json.loads((c.base/'live/metadata.json').read_text(encoding='utf8'))
    c.decoder=c.session(c.base/'live/decoder.onnx')
    c.joiner=c.session(c.base/'live/joiner.onnx')
    model=c.session(c.base/'live/encoder.onnx')

def score(item):
    i,row=item
    x=audio[row['id']].astype(np.float32)/32768
    data=subprocess.check_output(['ffmpeg','-loglevel','error','-f','f32le','-ar','16000','-ac','1','-i','pipe:0','-af','atempo=1.25','-f','f32le','pipe:1'],input=x.tobytes())
    fast=np.frombuffer(data,dtype=np.float32).copy()
    ref=row['reference'].split()
    def errors(y):
        hyp=c.run(model,front(c.torch.from_numpy(y)[None])[0].numpy()).strip()
        return c.edit_distance(ref,hyp.split()),c.edit_distance(row['reference'].strip(),hyp)
    baseline=c.edit_distance(ref,row['offline'].split())
    return [i,row['lang'],len(ref),baseline,*errors(mix(x,5200+i)),*errors(fast),*errors(mix(fast,5200+i)),len(row['reference'].strip()),c.edit_distance(row['reference'].strip(),row['offline'].strip())]

if __name__=='__main__':
    with (root/'model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==300
    with ProcessPoolExecutor(max_workers=3,initializer=setup) as pool,(root/'phase1/speed.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow('index lang words baseline noise10 noise10_C fast125 fast125_C both both_C chars baseline_C'.split())
        for row in pool.map(score,enumerate(rows)):
            out.writerow(row)
            if row[0]%10==9:
                f.flush()
                print(row[0]+1,flush=True)
