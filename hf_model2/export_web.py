import argparse,json,sys
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
import numpy as np
import torch
from scripts.export_zipformer2_onnx import (
    OnnxDecoder, OnnxEncoder, OnnxJoiner, convert_scaled_to_non_scaled,
)
sys.path.insert(0,str(Path(sys.prefix)/'live_deps'))
from src.streaming.live_v5 import load
from src.audio.features import LogMel
import onnxruntime as ort
torch.set_num_threads(2)
parser=argparse.ArgumentParser(description='Export V5 browser inference assets')
parser.add_argument('--out',type=Path,default=base/'static')
p=parser.parse_args().out
p.mkdir(exist_ok=True)
m,tok=load()
convert_scaled_to_non_scaled(m,inplace=True)
e=OnnxEncoder(m).eval()
d=OnnxDecoder(m).eval()
j=OnnxJoiner(m).eval()
from export_tail import export
export(p/'encoder.onnx',model=m)
st=e.get_init_states()
assert all(not t.any() for t in st)

ctx=torch.tensor([[-1]*7+[0]])
for name,mod,args,count in [('decoder',d,(ctx,),1),('joiner',j,(torch.zeros(1,256),torch.ones(1,256)),2)]:
    f=p/(name+'.onnx')
    torch.onnx.export(mod,args,str(f),opset_version=17,input_names=['i'+str(i) for i in range(count)],output_names=['o0'])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    sess=ort.InferenceSession(str(f),opts,providers=['CPUExecutionProvider'])
    v=sess.run(None,{'i'+str(i):a.numpy() for i,a in enumerate(args)})[0]
    y=mod(*args)
    print(name,v.shape,abs(v-y.detach().numpy()).max(),len(sess.get_inputs()),flush=True)
    assert np.allclose(v,y.detach().numpy(),atol=.001,rtol=.001)
front=LogMel()
(p/'metadata.json').write_text(json.dumps(dict(tokens=tok.itos,states=[list(t.shape) for t in st],fb=[[[int(i),float(row[i])] for i in row.nonzero().flatten()] for row in front.fb],win=front.window.tolist())),encoding='utf8')

