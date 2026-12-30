"""Compare ONNX projections with the unmodified V5 CPU streaming reference."""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base.parent),str(Path(sys.prefix)/'live_deps')]
from src.streaming.live_v5 import load
from src.streaming.v5_r1 import V5Stream

@torch.inference_mode()
def compare(paths):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model,_=load()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    sessions=[ort.InferenceSession(str(p),opts,providers=['CPUExecutionProvider']) for p in paths]
    for prefix in (0,5120):
        errors=[[] for _ in paths]
        for n in range(1,19):
            # Both even and odd feature counts, plus a partial hop.
            samples=prefix+400+(2*n+6+n%2)*160+79
            x=torch.randn(samples)*0.06
            stream=V5Stream(model)
            expected=[]
            def collect(y):
                expected.append(model.joiner.encoder_proj(y).numpy())
                stream.frames+=y.size(1)
            stream._emit=collect
            stream.push(x,final=True)
            expected=np.concatenate(expected,axis=1)
            for session,values in zip(sessions,errors):
                states=[np.zeros(a.shape,np.int64 if a.type=="tensor(int64)" else np.float32) for a in session.get_inputs()[1:] if a.name!="valid"]
                chunks=[]
                for i in range(0,len(x),5120):
                    tail=x[i:i+7440]
                    valid=(stream.front.num_frames(len(tail))-7)//2
                    if valid<=0: break
                    feats=stream.front(F.pad(tail,(0,7440-len(tail)))[None]).numpy()
                    feeds={'i'+str(j):v for j,v in enumerate([feats]+states)}
                    if any(a.name=='valid' for a in session.get_inputs()):
                        feeds['valid']=np.array([valid],np.int64)
                    out,*states=session.run(None,feeds)
                    chunks.append(out[:,:(valid+1)//2])
                actual=np.concatenate(chunks,axis=1)
                assert actual.shape==expected.shape
                values.append(float(np.abs(actual-expected).max()))
        for path,values in zip(paths,errors):
            print(path,'prefix',prefix,'max error',max(values),'within 0.001',sum(v<.001 for v in values),'/18',flush=True)
        assert max(errors[-1])<.001

if __name__=='__main__':
    compare(sys.argv[1:] or [base/'live/encoder.onnx'])

