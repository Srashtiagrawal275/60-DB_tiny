import sys,torch,json
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(Path(sys.prefix)/'live_deps')]
from src.models.zipformer2.asr_model import Zipformer2Transducer
from src.text.tokenizer import SPTokenizer
from torch import nn
torch.set_num_threads(1)
CFG=dict(encoder_dim=(192,256,320,384,320,256),feedforward_dim=(496,768,928,1312,928,768),num_encoder_layers=(2,2,3,3,3,2),encoder_unmasked_dim=(192,192,192,192,192,192),decoder_dim=384,joiner_dim=392,context_size=2,chunk_size=16,left_context_frames=128)
class Predictor(nn.Module):
    def __init__(self,local):
        super().__init__()
        self.local=local
        self.memory=nn.LSTM(384,384,batch_first=True)
        self.gate=nn.Linear(384,384)
    def combine(self,x,state=None):
        h,state=self.memory(x,state)
        return x+torch.sigmoid(self.gate(x))*h,state
    def forward(self,y,need_pad=True):
        return self.combine(self.local(y,need_pad=need_pad))[0]
class V6(Zipformer2Transducer):
    def __init__(self):
        super().__init__(80,1024,**CFG)
        self.decoder=Predictor(self.decoder)
    def _dec_step(self,ctx):
        raise RuntimeError('Use recurrent state. The V5 suffix-only beam cache is invalid for V6.')
    def predict(self,ctx,state):
        p,h=self.decoder.combine(self.decoder.local(ctx,need_pad=False),state)
        return self.joiner.decoder_proj(p[:,0]),h
    def init_decoder_state(self,batch,device):
        ctx=torch.full((batch,2),-1,device=device,dtype=torch.long)
        ctx[:,-1]=0
        d,h=self.predict(ctx,None)
        return dict(ctx=ctx,dproj=d,memory=h,hyps=[[] for _ in range(batch)])
    def _greedy_frames(self,enc,lens,st,max_symbols):
        ep=self.joiner.encoder_proj(enc)
        for i in range(ep.size(1)):
            active=i<lens
            for _ in range(max_symbols):
                token=self.joiner.output_linear(torch.tanh(ep[:,i]+st['dproj'])).argmax(-1)
                active=active & token.ne(0)
                if not active.any():break
                st['ctx'][active]=torch.stack([st['ctx'][active,-1],token[active]],1)
                d,h=self.predict(st['ctx'],st['memory'])
                st['dproj'][active]=d[active]
                st['memory']=tuple(torch.where(active[None,:,None],x,y) for x,y in zip(h,st['memory']))
                for j in active.nonzero().flatten().tolist():st['hyps'][j].append(int(token[j]))
        return st
    def context(self,size):
        if size not in (16,32,64,-1) or (not self.training and size!=16):raise ValueError(size)
        self.encoder.chunk_size=(size,)
    def train(self,mode=True):
        super().train(mode)
        if not mode:self.context(16)
        return self
def tokenizer():
    return SPTokenizer(ROOT/'reports/E11/sp1024.model')
