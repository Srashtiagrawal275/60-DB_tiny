"""Single-utterance 16 kHz float PCM streaming adapter for V5, revision 1."""
import torch
import torch.nn.functional as F
from src.audio.features import LogMel

class V5Stream:
    """push returns newly emitted IDs. Call with final=True once, including for empty input."""
    @torch.no_grad()
    def __init__(self,model):
        if model.training or model.stream_chunk_frames()!=(45,32):
            raise ValueError('Expected eval-mode V5 geometry')
        self.m=model
        self.dev=next(model.parameters()).device
        self.front=LogMel().to(self.dev)
        self.enc=model.init_stream_state(1,self.dev)
        self.dec=model.init_decoder_state(1,self.dev)
        self.buf=torch.empty(0,device=self.dev)
        self.samples=self.frames=0
        self.closed=False

    def _emit(self,x):
        n=x.shape[1]
        if n:
            lens=torch.tensor([n],device=self.dev)
            self.dec=self.m._greedy_frames(x,lens,self.dec,5)
            self.frames+=n

    def _finish(self):
        # LogMel uses complete, uncentered windows. Padding PCM here can create
        # an extra convolution frame that leaks into the last ConvNeXt outputs.
        n=self.buf.numel()
        F_real=self.front.num_frames(n)
        valid=max(0,(F_real-7)//2)
        if not valid:return
        feats=self.front(self.buf[None])
        embed=self.m.encoder_embed
        x=embed.conv(self.m._norm(feats).unsqueeze(1))
        # ConvNeXt uses zero right context at the end, not fabricated speech.
        right=embed.convnext.padding[0]
        assert x.size(2)==valid
        x=F.pad(x,(0,0,0,right))
        x,_=embed.convnext.streaming_forward(x,self.enc[-2])
        x=embed.out_norm(embed.out(x.transpose(1,2).flatten(2)))
        states=self.enc[:-2]
        processed=self.enc[-1]
        for block in x.split(self.m.chunk_size,dim=1):
            # Only real subsampled frames enter the encoder or decoder.
            size=block.size(1)
            L=self.m.left_context_frames
            history=(processed[:,None]<=torch.arange(L,device=self.dev)[None,:]).flip(1)
            mask=F.pad(history,(0,size),value=False)
            lens=torch.tensor([size],device=self.dev)
            # Offline clamps the scale width only for a whole utterance
            # shorter than a chunk. Otherwise a tail uses the full grid.
            width=self.m.chunk_size if self.frames else 0
            enc,out,states=self.m.encoder.streaming_forward(
                block.transpose(0,1),lens,states,mask,scale_width=width)
            assert int(out[0])==(size+1)//2
            self._emit(enc[:int(out[0])].transpose(0,1))
            processed=processed+size

    @torch.no_grad()
    def push(self,pcm,final=False):
        if self.closed:raise RuntimeError('Stream already finalized')
        if pcm.ndim!=1 or not pcm.is_floating_point():raise ValueError('Expected mono floating PCM')
        start=len(self.dec['hyps'][0])
        self.samples+=pcm.numel()
        self.buf=torch.cat((self.buf,pcm.to(self.dev,dtype=torch.float32)))
        while self.buf.numel()>=7440:  # 44 hops + 400 samples
            feats=self.front(self.buf[None,:7440])
            x,self.enc=self.m.forward_chunk(feats,self.enc)
            self._emit(x)
            self.buf=self.buf[5120:]  # 32 hops
        self.buf=self.buf.clone()
        if final:
            self._finish()
            expected=int(self.m.output_lengths(torch.tensor([self.front.num_frames(self.samples)]))[0])
            if self.frames!=expected:raise RuntimeError((self.frames,expected))
            self.closed=True
            self.buf=self.buf[:0]
        return self.dec['hyps'][0][start:]
