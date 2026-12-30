"""Compare old and updated CPU ONNX inference with the same reference LogMel."""
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
from src.audio.features import LogMel
from src.evaluation.metrics import edit_distance

torch.set_num_threads(1)
opts=ort.SessionOptions()
opts.intra_op_num_threads=1
def session(name):
    return ort.InferenceSession(str(name),opts,providers=['CPUExecutionProvider'])

def run(model,feats):
    states=[np.zeros(shape,np.float32) for shape in meta['states'][:-1]]+[np.zeros(1,np.int64)]
    variable=any(i.name=='valid' for i in model.get_inputs())
    ctx=np.array([[-1]*7+[0]],np.int64)
    predict=lambda: decoder.run(None,{'i0':ctx})[0]
    dec=predict()
    ids=[]
    for i in range(0,len(feats),32):
        part=feats[i:i+45]
        valid=(len(part)-7)//2
        if valid<1:break
        x=np.broadcast_to(silence,(1,45,80)).copy()
        x[0,:len(part)]=part
        feeds={'i'+str(j):t for j,t in enumerate([x]+states)}
        if variable:feeds['valid']=np.array([valid],np.int64)
        out,*states=model.run(None,feeds)
        for enc in out[0,:(valid+1)//2]:
            for _ in range(5):
                token=int(joiner.run(None,{'i0':enc[None],'i1':dec})[0].argmax())
                if not token:break
                ids.append(token)
                ctx[0,:-1]=ctx[0,1:]
                ctx[0,-1]=token
                dec=predict()
    return ''.join(meta['tokens'][i] for i in ids).strip()

if __name__=='__main__':
    root=base.parent/'reports'
    meta=json.loads((base/'live/metadata.json').read_text(encoding='utf8'))
    decoder=session(base/'live/decoder.onnx')
    joiner=session(base/'live/joiner.onnx')
    models=[session(base/'previous_encoder.onnx'),session(base/'live/encoder.onnx')]
    front=LogMel()
    silence=front(torch.zeros(1,400)).numpy()
    with np.load(root/'model2_v5_averaged_qualification/dev_audio.npz') as audio, (root/'model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig') as f, (root/'v5_noise/encoder_comparison.csv').open('w',newline='') as dest:
        writer=csv.writer(dest)
        writer.writerow(['index','lang','words','old_match','old_errors','old_seconds','new_match','new_errors','new_seconds'])
        for i,r in enumerate(csv.DictReader(f)):
            x=torch.from_numpy(audio[r['id']].astype(np.float32)/32768)
            feats=front(x[None])[0].numpy()
            ref=r['reference'].split()
            row=[i,r['lang'],len(ref)]
            for model in models:
                start=time.perf_counter()
                text=run(model,feats)
                row.extend([int(text==r['offline'].strip()),edit_distance(ref,text.split()),round(time.perf_counter()-start,5)])
            writer.writerow(row)
            if i%50==49:print(i+1,flush=True)
