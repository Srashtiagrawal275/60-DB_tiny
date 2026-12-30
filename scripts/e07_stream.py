"""Opt-in CPU V5 bounded convolution replay. Use a dedicated model per setting."""
from e01_eval import torch,LogMel,load
from e03_stream_beam import BeamStream,BeamState
import torch.nn.functional as F

def attention(fn,width):
    def forward(*a,**kw):
        weights,state=fn(*a,**kw)
        extra=weights.size(-2)-width
        if extra>0:
            # Relative positions are unchanged. Remove preview keys from center
            # queries, and expire one old chunk for provisional preview queries.
            weights[...,:width,-extra:]=0
            weights[...,width:,:width]=0
            norm=weights.sum(-1,keepdim=True)
            weights=weights/norm
        return weights,state
    return forward

def convolution(mod,width,context,neutral):
    def forward(x,cache,scale_width=0):
        n=x.size(-1)
        center=min(n,width)
        radius=mod.kernel_size//2
        both=torch.cat([cache,x],-1)
        # Commit the center only. Preview is recomputed on the next packet.
        new=both[...,center:center+radius].clone()
        if context:
            branch=mod.chunkwise_conv(both)[...,radius:]
        else:
            assert n<=width
            branch=mod.chunkwise_conv(x)
        if not neutral:
            grid=mod._get_chunk_scale(scale_width or min(n,width))
            branch=branch*torch.cat([grid[:,:center],grid[:,:n-center]],-1)
        return mod.causal_conv(both)+branch,new
    return forward

def build(name):
    if name not in ('A','B80','B160','C','D80','D160'):raise ValueError(name)
    m,t=load()
    assert m.encoder.chunk_size==(16,) and m.encoder.left_context_frames==(128,)
    m.e07=name
    if name=='A':return m,t
    for i,stack in enumerate(m.encoder.encoders):
        ds=m.encoder.downsampling_factor[i]
        assert 16%ds==0
        width=16//ds
        layers=(stack if ds==1 else stack.encoder).layers
        for layer in layers:
            att=layer.self_attn_weights
            att.streaming_forward=attention(att.streaming_forward,width)
            for conv in (layer.conv_module1,layer.conv_module2):
                mod=conv.depthwise_conv
                mod.streaming_forward=convolution(mod,width,name[0] in 'BD',name[0] in 'CD')
    return m,t

class Stream(BeamStream):
    def __init__(self,m):
        super().__init__(m)
        self.preview=int(m.e07[1:] or 0)//20
        self.need=7440+320*self.preview
        self.bounds=[]
        self.trace=None
    def _block(self,x):
        n=x.size(1)
        size=min(n,16)
        assert 0<n<=16+self.preview
        old=self.enc[:-2]
        pos=self.enc[-1]
        mask=F.pad((pos[:,None]<=torch.arange(128)[None,:]).flip(1),(0,n),value=False)
        enc,_,new=self.m.encoder.streaming_forward(x.transpose(0,1),torch.tensor([n]),old,mask,
                                                scale_width=16 if self.frames or n>=16 else 0)
        if n>16:
            # Shift attention caches back by the provisional frame count.
            offset=0
            for stack,ds in zip(self.m.encoder.encoders,self.m.encoder.downsampling_factor):
                p=(n-16+ds-1)//ds
                for _ in range(stack.num_layers):
                    for j,axis in enumerate((0,2,0,0)):
                        k=offset+j
                        a,b=old[k],new[k]
                        length=b.size(axis)
                        new[k]=torch.cat([a.narrow(axis,16//ds,p),b.narrow(axis,0,length-p)],axis)
                    offset+=6
        self.enc[:-2]=new
        self.enc[-1]=pos+size
        z=enc[:(size+1)//2].transpose(0,1)
        if not torch.isfinite(z).all():raise RuntimeError('nonfinite attention')
        if self.trace is not None:self.trace.append(z.clone())
        self._emit(z)
    @torch.inference_mode()
    def push(self,pcm,final=False):
        if not self.preview:return super().push(pcm,final)
        if self.closed:raise RuntimeError('closed')
        if pcm.ndim!=1 or not pcm.is_floating_point():raise ValueError('mono PCM')
        self.samples+=len(pcm)
        self.buf=torch.cat([self.buf,pcm.float().cpu()])
        embed=self.m.encoder_embed
        while len(self.buf)>=self.need or final:
            regular=len(self.buf)>=self.need
            end=min(self.need,len(self.buf))
            if self.front.num_frames(end)<9:break
            f=self.front(self.buf[None,:end])
            raw=embed.conv(self.m._norm(f).unsqueeze(1))
            prev=self.enc[-2]
            keep=min(16,raw.size(2))
            self.enc[-2]=torch.cat([prev,raw[:,:,:keep]],2)[:,:,-prev.size(2):].clone()
            if not regular:raw=F.pad(raw,(0,0,0,embed.convnext.padding[0]))
            x,_=embed.convnext.streaming_forward(raw,prev)
            x=embed.out_norm(embed.out(x.transpose(1,2).flatten(2)))
            self.bounds.append(self.samples-len(self.buf)+end)
            self._block(x[:,:16+self.preview])
            self.buf=self.buf[5120:]
            if keep<16:break
        self.buf=self.buf.clone()
        if final:
            expected=int(self.m.output_lengths(torch.tensor([self.front.num_frames(self.samples)]))[0])
            assert self.frames==expected,(self.frames,expected)
            self.closed=True
        return self.dec['hyps'][0].copy()

@torch.inference_mode()
def offline(m,x):
    # Full-wave frontend, same finite encoder windows and committed history.
    s=Stream(m)
    f=s.front(x[None])
    ll=torch.tensor([f.size(1)])
    if not s.preview:
        enc,_=m.encode(f,ll) if m.e07=='A' else (None,None)
        if enc is not None:return BeamState(m).advance(enc)
    z,_=m.encoder_embed(m._norm(f),ll)
    for i in range(0,z.size(1),16):s._block(z[:,i:i+16+s.preview])
    return s.dec['hyps'][0]
