"""Compare padded embeddings with single-utterance inference on fixed diagnostic cases."""
from replay_hain import p,root,load,LogMel
from src.data.packed import feature_lengths
import torch,numpy as np,csv
out=root/'reports/v5_decoder_audit'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,_=load()
    rows=list(csv.DictReader((p/'paired_scores.csv').open(encoding='utf-8-sig')))
    clips=list(csv.DictReader((out/'padding.csv').open()))
    data=np.load(p/'dev_audio.npz')
    front=LogMel()
    embed=m.encoder_embed
    with (out/'layers.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','padding','valid_conv','valid_convnext','valid_masked_convnext','encoder','encoder_after_mask'])
        for row in clips:
            i=int(row['index'])
            x=torch.from_numpy(data[rows[i]['id']].astype(np.float32)/32768)
            n=len(x)
            lengths=feature_lengths(torch.tensor([n]))
            valid=(int(lengths[0])-7)//2
            def run(pad):
                sizes=feature_lengths(torch.tensor([n,n+pad]))
                feat=front(torch.stack([torch.nn.functional.pad(x,(0,pad)),torch.zeros(n+pad)]))
                conv=embed.conv(m._norm(feat).unsqueeze(1))
                raw=embed.convnext(conv)
                def mask(z):
                    z=z.clone()
                    z[0,:,valid:]=0
                    return z
                masked=embed.convnext(mask(conv))
                normal,_=m._encode_dense(feat,sizes)
                hook=embed.convnext.register_forward_pre_hook(lambda module,args:(mask(args[0]),))
                try: corrected,_=m._encode_dense(feat,sizes)
                finally:hook.remove()
                return [v[0,:,:valid] for v in (conv,raw,masked)]+[v[0,:(valid+1)//2] for v in (normal,corrected)]
            base=run(0)
            pad=max(int(row['padA']),int(row['padB']))
            vals=run(pad)
            w.writerow([i,pad,*[float((a-b).abs().max()) for a,b in zip(base,vals)]])
            f.flush()
if __name__=='__main__':main()

