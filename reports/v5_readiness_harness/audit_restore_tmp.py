from audit_v5_tmp import *
from src.models.zipformer2.optim import ScaledAdam,Eden
o=torch.load(c['meta']['widened_from']['path'],map_location='cpu',weights_only=False)
old=Zipformer2Transducer(80,len(t),**o['meta']['preset']);old.load_state_dict(o['model'])
opt=ScaledAdam(old.named_parameters(),lr=.045,clipping_scale=2.)
sch=Eden(opt,7500,3.5,warmup_batches=500)
opt.load_state_dict(o['opt']);sch.load_state_dict(o['sched'])
sc=torch.cuda.amp.GradScaler();sc.load_state_dict(o['scaler'])
print('restore',opt.param_groups[0]['lr'],sch.state_dict(),sc.get_scale(),len(opt.state))
print('old moments',[tuple(v['exp_avg_sq'].shape) for v in opt.state.values() if 'exp_avg_sq' in v and tuple(v['exp_avg_sq'].shape[-3:])==(256,4,2)])
m.eval();old.eval();ds=PackedAudio('D:/STT-60db-data/packed','v1_cv27_india_dev')
exec("with torch.no_grad():\n for lang in ['en']:\n"+open('audit_smoke_tmp.py').read().split("for lang in ['hi','hi-en','en']:\n")[1].split("print('done stream')")[0])


