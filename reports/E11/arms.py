from probe import *
from src.streaming.live_v5 import load
import torchaudio
class Test(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.v,self.t=load()
        self.v.requires_grad_(False)
        self.v.joiner.requires_grad_(True)
        self.arm=arm
        if arm=='capacity':
            self.add=nn.Sequential(nn.Linear(224,512),nn.SiLU(),nn.Linear(512,224))
        elif arm=='memory':
            self.add=nn.ModuleList([nn.LSTM(256,128,batch_first=True),nn.Linear(128,256)])
        if hasattr(self,'add'):
            nn.init.zeros_(self.add[-1].weight);nn.init.zeros_(self.add[-1].bias)
    def acoustic(self,x):
        return x+self.add(x) if self.arm=='capacity' else x
    def pred(self,y):
        p=self.v.decoder(y)
        if self.arm=='memory':p=p+self.add[1](self.add[0](p)[0])
        return p
    def loss(self,x,l,y,u):
        z=self.v.joint_logits(self.acoustic(x),self.pred(F.pad(y,(1,0))))
        return torchaudio.functional.rnnt_loss(z,y.int(),l.int(),u.int(),blank=0,reduction='sum')/u.sum()
    @torch.no_grad()
    def decode(self,dev):
        self.cpu().eval()
        v=self.v
        for off in range(0,len(dev),24):
            a=dev[off:off+24]
            e=nn.utils.rnn.pad_sequence([x for x,_ in a],batch_first=True)
            ll=torch.tensor([len(x) for x,_ in a])
            ep=v.joiner.encoder_proj(self.acoustic(e))
            ctx=torch.full((len(a),8),-1);ctx[:,-1]=0
            h=[[] for _ in a];state=None
            def step(ctx,state):
                d=v.decoder(ctx,need_pad=False)
                if self.arm=='memory':
                    z,state=self.add[0](d,state)
                    d=d+self.add[1](z)
                return v.joiner.decoder_proj(d[:,0]),state
            dp,state=step(ctx,state)
            for j in range(e.shape[1]):
                live=j<ll
                for _ in range(5):
                    token=v.joiner.output_linear(torch.tanh(ep[:,j]+dp)).argmax(-1)
                    live=live & (token!=0)
                    if not live.any():break
                    ctx[live]=torch.cat([ctx[live,1:],token[live,None]],dim=1)
                    nd,ns=step(ctx,state)
                    dp[live]=nd[live]
                    if ns is not None:state=tuple(torch.where(live[None,:,None],y,x) for x,y in zip(state,ns))
                    for i in live.nonzero().flatten().tolist():h[i].append(int(token[i]))
            if self.arm=='base':
                st=v.init_decoder_state(len(a),'cpu')
                assert h==v._greedy_frames(e,ll,st,5)['hyps']
            if self.arm=='memory':
                for i in range(len(a)):
                    q=self.pred(torch.tensor([[0]+h[i]]))
                    assert torch.allclose(dp[i],v.joiner.decoder_proj(q[0,-1]),atol=1e-4,rtol=1e-4)
            for (_,r),ids in zip(a,h):yield r,self.t.decode(ids)
def main():
    tr,dev=data()
    initial=None
    for arm in ['base','control','capacity','memory']:
        torch.manual_seed(110)
        m=Test(arm)
        if arm!='base':
            m.cuda()
            groups=[dict(params=m.v.joiner.parameters(),lr=2e-5)]
            if hasattr(m,'add'):groups.append(dict(params=m.add.parameters(),lr=.0005))
            opt=torch.optim.AdamW(groups,weight_decay=0)
            print(arm,'params',sum(p.numel() for p in m.parameters()),flush=True)
            losses=[];start=time.time()
            for i in range(0,len(tr),12):
                opt.zero_grad()
                loss=m.loss(*batch(tr[i:i+12],m.t))
                if not i:
                    if initial is None:initial=loss.item()
                    assert abs(loss.item()-initial)<1e-5
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                opt.step();losses.append(loss.item())
                if len(losses)%64==0 or i==0:print(arm,len(losses),sum(losses[-64:])/len(losses[-64:]),time.time()-start,torch.cuda.max_memory_allocated(),flush=True)
            with (D/(arm+'.pt')).open('xb') as f:torch.save({k:v.detach().cpu() for k,v in m.named_parameters() if v.requires_grad},f)
        save(arm,m.decode(dev))
        print(arm,'decoded',flush=True)
if __name__=='__main__':main()
