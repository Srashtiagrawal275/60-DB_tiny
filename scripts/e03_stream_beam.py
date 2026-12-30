"""Opt-in CPU beam decoder. Push returns the entire revisable token hypothesis."""
import torch
import numpy as np
from src.streaming.v5_r1 import V5Stream

class BeamState:
    def __init__(self,m,width=4):
        self.m=m
        self.width=width
        self.ctx=m.context_size
        self.paths={(-1,)*(self.ctx-1)+(0,):0.}
        self.cache={}

    @torch.no_grad()
    def advance(self,enc):
        m=self.m
        width=self.width
        ctx=self.ctx
        cap=5
        paths=self.paths
        cache=self.cache
        if len(cache)>2048:cache.clear()
        def merge(dest,h,v):
            dest[h]=float(np.logaddexp(dest[h],v)) if h in dest else float(v)
        for frame in m.joiner.encoder_proj(enc)[0]:
            done={}
            for depth in range(cap):
                keys=list(paths)
                need=list(dict.fromkeys(k[-ctx:] for k in keys if k[-ctx:] not in cache))
                if need:
                    cache.update(zip(need,m._dec_step(torch.tensor(need)).unbind()))
                dp=torch.stack([cache[k[-ctx:]] for k in keys])
                lp=m.joiner.output_linear(torch.tanh(frame+dp)).log_softmax(-1).numpy()
                lp=lp.astype(np.float64)+np.array(list(paths.values()))[:,None]
                for k,v in zip(keys,lp[:,0]):merge(done,k,v)
                lp[:,0]=-np.inf
                flat=lp.ravel()
                best=np.argpartition(-flat,width-1)[:width]
                paths={}
                for index in best:
                    i,t=divmod(int(index),lp.shape[1])
                    h=keys[i]+(t,)
                    if depth+1==cap:merge(done,h,flat[index])
                    else:paths[h]=float(flat[index])
                if len(done)>=width and max(flat[best])<sorted(done.values())[-width]-5:break
            paths=dict(sorted(done.items(),key=lambda z:-z[1])[:width])
        self.paths=paths
        return list(next(iter(paths))[ctx:])

class BeamStream(V5Stream):
    def __init__(self,m):
        if next(m.parameters()).device.type!='cpu':raise ValueError('CPU only')
        super().__init__(m)
        self.search=BeamState(m)
    def _emit(self,x):
        if x.shape[1]:
            self.dec['hyps'][0]=self.search.advance(x)
            self.frames+=x.shape[1]
    def push(self,pcm,final=False):
        super().push(pcm,final)
        return self.dec['hyps'][0].copy()
