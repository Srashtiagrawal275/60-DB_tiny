"""Export one streaming graph with variable-length final blocks."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
import onnxruntime as ort
import numpy as np
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base.parent),str(Path(sys.prefix)/'live_deps')]
from scripts.export_zipformer2_onnx import OnnxEncoder,convert_scaled_to_non_scaled
from src.streaming.live_v5 import load
from src.models.zipformer2.zipformer import SimpleDownsample

from src.models.zipformer2.scaling import ChunkCausalDepthwiseConv1d

class WebConv(ChunkCausalDepthwiseConv1d):
    def streaming_forward(self,x,cache,scale_width):
        # Python uses the current sequence width for a short first block.
        # For later blocks, align right-edge scales to the nominal grid.
        n=x.size(2)
        joined=torch.cat([cache,x],dim=2)
        width=torch.maximum(scale_width,torch._shape_as_tensor(x)[2])
        k=self.kernel_size
        left,right=self.chunkwise_conv_scale.unbind(0)
        # The extra zero at the outside of each scale array is neutral.
        pos=torch.arange(n)
        l=F.pad(left,(0,1)).index_select(1,pos.clamp(max=k))
        r=F.pad(right,(1,0)).index_select(1,(k+1-width+pos).clamp(min=0))
        y=self.causal_conv(joined)+self.chunkwise_conv(x)*(1+(l+r))
        return y,joined[:,:,-(k//2):]

class WebDownsample(SimpleDownsample):
    def forward(self,src):
        # Streaming export normally assumes a multiple of ds. Repeat the last
        # real frame for an incomplete group, as in eager SimpleDownsample.
        ds=self.downsample
        n=src.size(0)
        last=((n+ds-1)//ds)*ds
        src=torch.cat([src,src[-1:].expand(ds-1,-1,-1)])[:last]
        return (src.reshape(-1,ds,1,src.size(2))*self.bias.softmax(0)[:,None,None]).sum(1)

class WebEncoder(OnnxEncoder):
    def forward(self,x,states,valid):
        embed=self.encoder_embed
        z=embed.conv(((x-self.mean)/self.std).unsqueeze(1))
        # valid includes up to three right-context frames for ConvNeXt.
        z=z*(torch.arange(19)<valid)[None,None,:,None]
        z,cache=embed.convnext.streaming_forward(z,states[-2])
        size=valid.clamp(max=self.chunk_size)
        z=embed.out_norm(embed.out(z.transpose(1,2).flatten(2)))[:,:size[0]]
        processed=states[-1]
        mask=(processed[:,None]<=torch.arange(self.left_context_len)).int().flip(1)
        mask=torch.cat([mask,torch.zeros_like(z[:,:,0],dtype=torch.int32)],1)
        enc,_,updated=self.encoder.streaming_forward(z.transpose(0,1),size,states[:-2],mask,scale_width=processed.clamp(max=1)*self.chunk_size)
        return self.encoder_proj(enc.transpose(0,1)),updated+[cache,processed+size]

def export(path,model=None):
    torch.set_num_threads(2)
    if model is None:
        model,_=load()
        convert_scaled_to_non_scaled(model,inplace=True)
    net=WebEncoder(model).eval()
    for layer in net.modules():
        if isinstance(layer,SimpleDownsample):
            layer.__class__=WebDownsample
        elif isinstance(layer,ChunkCausalDepthwiseConv1d):
            layer.__class__=WebConv
    states=net.get_init_states()
    names=['i'+str(i) for i in range(len(states)+1)]
    torch.manual_seed(42)
    x=torch.randn(1,45,80)
    torch.onnx.export(net,(x,states,torch.tensor([19])),str(path),opset_version=17,
        input_names=names+['valid'],output_names=['o'+s[1:] for s in names])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    for n in list(range(1,20))+list(range(18,0,-1)):
        feeds=dict(zip(names,[t.numpy() for t in [x]+states]))
        out=session.run(None,dict(feeds,valid=np.array([n],dtype=np.int64)))[0]
        with torch.no_grad():
            ref,updated=net(x,states,torch.tensor([n]))
        if n==19: states=updated
        print(n,out.shape,abs(out-ref.numpy()).max(),flush=True)
        np.testing.assert_allclose(out,ref.numpy(),atol=.001,rtol=.001)

if __name__=='__main__':
    export(Path(sys.argv[1]))
