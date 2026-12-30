"""Hold a single utterance and valid length constant; vary only the padded extent."""
import csv,sys,json
from pathlib import Path
import numpy as np
import torch
from replay_hain import load,plain,nasal,p,root,LogMel
from src.data.packed import duration_batches,feature_lengths
from src.evaluation.metrics import edit_distance

def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,tok=load()
    assert hasattr(m,'_encode_dense')
    front=LogMel()
    rows=read(p/'paired_scores.csv')
    audio=np.load(p/'dev_audio.npz')
    class Dataset:
        items=[dict(n=round(16000*float(r['seconds']))) for r in rows]
        def seconds(self,i):return self.items[i]['n']/16000
        def __len__(self):return len(rows)
    ds=Dataset()
    subset=sorted([i for i,r in enumerate(rows) if r['lang'] in ('hi','hi-en') and {nasal,plain}.intersection(r['reference'].split())],key=ds.seconds)
    def lengths(groups):
        return {i:ds.items[max(g,key=ds.seconds)]['n'] for g in groups for i in g}
    primary=lengths(duration_batches(ds,90,False))
    alt=lengths([subset[i:i+12] for i in range(0,len(subset),12)])
    panel=read(root/'reports/v5_hain_panel/pairs.csv')
    bad=sorted({int(r['index']) for r in panel if r['replay_equal']=='0'})
    good={int(r['index']) for r in panel if r['replay_equal']=='1'}
    cases=bad.copy()
    for i in bad:
        j=min(good,key=lambda j:(rows[j]['lang']!=rows[i]['lang'],abs(ds.seconds(i)-ds.seconds(j)),j))
        cases.append(j);good.remove(j)
    legacy='--legacy' in sys.argv
    encode=m._encode_dense if legacy else m.encode
    dest='padding_legacy.csv' if legacy else 'padding_fixed.csv'
    with (root/'reports/v5_decoder_audit'/dest).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','previous_change','padA','padB','valid_feature_maxdiff','encoder_maxdiff','A_equals_saved','B_equals_saved','A_diff_B','single_equals_A','single_equals_B','single_edits','A_edits','B_edits'])
        for i in cases:
            r=rows[i]
            x=torch.from_numpy(audio[r['id']].astype(np.float32)/32768)
            n=x.numel()
            assert ds.items[i]['n']==n
            fl=feature_lengths(torch.tensor([n]))
            def run(size):
                # A silent second row supplies the maximum valid length required by subsampling.
                feats=front(torch.stack([torch.nn.functional.pad(x,(0,size-n)),torch.zeros(size)]))
                z,ll=encode(feats,feature_lengths(torch.tensor([n,size])))
                ll=ll[:1]
                z=z[:1,:ll.item()]
                ids=m._greedy_frames(z,ll,m.init_decoder_state(1,'cpu'),5)['hyps'][0]
                return feats[:1,:fl.item()],z,tok.decode(ids).strip()
            a,u,t=run(primary[i]);b,v,h=run(alt[i]);_,_,s=run(n)
            ref=r['reference'].split()
            w.writerow([i,int(i in bad),primary[i]-n,alt[i]-n,float((a-b).abs().max()),float((u-v).abs().max()),int(t==r['average'].strip()),int(h==r['average'].strip()),int(t!=h),int(s==t),int(s==h),*[edit_distance(ref,q.split()) for q in [s,t,h]]])
            f.flush()
            if legacy:continue
            assert t==h==s, i
            torch.testing.assert_close(u,v,rtol=1e-4,atol=1e-5)
if __name__=='__main__':main()
