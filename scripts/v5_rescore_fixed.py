"""Rescore the V5 primary and supplementary panels with padding-safe FP32 inference."""
from replay_hain import root,p,load,batches,LogMel,align,plain,nasal
import csv,json,time,torch,numpy as np
from src.evaluation.metrics import edit_distance
from collections import Counter,defaultdict
out=root/'reports/v5_decoder_audit'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    m,tok=load('cuda')
    front=LogMel().cuda()
    audio=np.load(p/'dev_audio.npz')
    rows=list(csv.DictReader((p/'paired_scores.csv').open(encoding='utf-8-sig')))
    results=defaultdict(Counter)
    with (out/'language_fixed.csv').open('w',newline='') as f:
        writer=None
        for j,(i,r,_,ids) in enumerate(batches(rows,audio,m,front),1):
            key=r['lang'] if r['source'].startswith('vaani') else 'extra-en'
            hyp=tok.decode(ids).strip()
            ref=r['reference'].strip()
            ops=align(ref.split(),hyp.split())
            counts=dict(clips=1,words=len(ref.split()),chars=len(ref),edits=sum(o!='M' for o,*_ in ops),
                char_edits=edit_distance(ref,hyp),prior_edits=int(r['average_edits']),prior_char_edits=int(r['average_C']),
                changed=int(hyp!=r['average'].strip()),hain=ref.split().count(nasal),
                correct_hain=sum(a==b==nasal for _,a,b,k in ops),correct_hai=sum(a==b==plain for _,a,b,k in ops),
                missing_mark=sum(a==nasal and b==plain for _,a,b,k in ops))
            results[key].update(counts)
            row=dict(index=i,lang=key,**counts)
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            if j%100==0:
                print(j,flush=True)
                f.flush()
    assert sum(v['clips'] for v in results.values())==len(rows)==1778
    for k,v in results.items():
        v['wer']=round(100*v['edits']/v['words'],2)
        v['cer']=round(100*v['char_edits']/v['chars'],2)
    (out/'language_fixed.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
