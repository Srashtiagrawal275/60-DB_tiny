"""Cache only frozen penultimate outputs. Check exact V5 reconstruction on every clip."""
from e01_train import *
import subprocess,sys
conditions=['original','cafe','traffic','speech','fast_cafe','office','kitchen']

def signal(c,i,wav,other,noises):
    x=wav[i]
    if c=='original':return x
    if c=='fast_cafe':
        b=subprocess.check_output(['ffmpeg','-loglevel','error','-f','f32le','-ar','16000','-ac','1','-i','pipe:0','-af','atempo=1.25','-f','f32le','pipe:1'],input=x.tobytes())
        x=np.frombuffer(b,dtype=np.float32).copy()
        c='cafe'
    if c=='speech':
        return mix(x,np.concatenate([other[120+(i+j)%(len(other)-120)] for j in range(4)]),10,i)
    name=dict(cafe='PCAFETER',traffic='STRAFFIC',office='OOFFICE',kitchen='DKITCHEN')[c]
    if name not in noises:noises[name]=env(name)
    return mix(x,noises[name],10,i)

def tail(m,h,x):
    encoder=m.encoder
    chunk,left=encoder.get_chunk_info()
    mask=encoder._get_attn_mask(x,chunk,left)
    y=h(x[:,:,:192],chunk_size=chunk,feature_mask=1.,src_key_padding_mask=torch.zeros((1,(len(x)+1)//2),device=x.device,dtype=torch.bool),attn_mask=mask)
    return encoder.downsample_output(torch.cat([y,x[:,:,192:]],-1)).permute(1,0,2)

@torch.inference_mode()
def cache():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    front=LogMel().cuda()
    rows,wav,sel,test,other=panel()
    prev=[]
    m.encoder.encoders[-2].register_forward_hook(lambda mod,args,y:prev.append(y))
    noises={}
    for c in conditions:
        path=out/(c+'.cache')
        if path.exists():continue
        if c in ('office','kitchen') and not (out/('OOFFICE.wav' if c=='office' else 'DKITCHEN.wav')).exists():continue
        cache={}
        for i in test:
            x=signal(c,i,wav,other,noises)
            f=front(torch.from_numpy(x)[None].cuda())
            ref,ll=m.encode(f,torch.tensor([f.size(1)],device='cuda'))
            z=prev.pop()
            check=tail(m,m.encoder.encoders[-1],z)
            assert torch.equal(check,ref) and ll.item()==check.size(1),(i,(check-ref).abs().max())
            cache[i]=(z.cpu(),hashlib.sha256(x).hexdigest())
        tmp=path.with_suffix('.partial')
        torch.save(cache,tmp)
        tmp.rename(path)
        print('checked',c,len(cache),flush=True)
if __name__=='__main__':cache()

