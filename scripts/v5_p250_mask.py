"""Exercise all 135 mask exceptions without changing any weights or data."""
from scripts.v5_p250_preflight import *
from src.training.v5_r1 import batch,losses
from src.data.packed import PackedAudio
from src.audio.features import LogMel
import torchaudio
from unittest.mock import patch
torch.set_num_threads(2)
m=initialize('cuda')[0].eval()
tok=Tokenizer.load(TOKEN);f=LogMel().cuda()
ds=PackedAudio(PD,'v1_val')
bad={d['id'] for d in csv.DictReader(open(R/'v5_r1_ctc.csv',encoding='utf8')) if d['norm_reason']!='feasible'}
ds.items=[d for d in rows(TRAIN) if d['id'] in bad]
assert len(ds.items)==len(bad)==135
native=torchaudio.functional.rnnt_loss
result={}
def check(logits,targets,T,U,**kw):
    with torch.enable_grad():
        z=logits.detach().requires_grad_()
        per=native(z,targets,T,U,blank=0,reduction='none')
        g=torch.autograd.grad(per.sum(),z)[0].flatten(1).norm(dim=1)
        assert torch.isfinite(per).all() and (per>0).all() and torch.isfinite(g).all() and (g>0).all()
        for row,l,v in zip(items,per.tolist(),g.tolist()):result[row['id']]=[l,v]
    return native(logits,targets,T,U,**kw)
with torch.no_grad(),patch.object(torchaudio.functional,'rnnt_loss',check):
    for ix in duration_batches(ds,25,False):
        wav,l,y,u,items=batch(ds,ix,tok)
        total,r,c,v=losses(m,f(wav.cuda()),feature_lengths(l).cuda(),y.cuda(),u.cuda())
        assert not v.any() and c.item()==0 and total.item()==r.item()
        assert abs(r.item()-sum(result[d['id']][0] for d in items)/u.sum().item())<1e-4
assert set(result)==bad
(P/'rnnt_only.json').write_text(json.dumps(result,indent=1))
print('PASS',len(result),min(v[1] for v in result.values()))
