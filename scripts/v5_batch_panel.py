"""Confirm new mixed-length batch inference against 300 single-clip token sequences."""
from replay_hain import root,p,load,LogMel
from src.data.packed import feature_lengths
import csv,json,torch,numpy as np,sys

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    mode=sys.argv[1] if len(sys.argv)>1 else 'cuda'
    assert mode in ('cpu','cuda','fp32')
    dev='cpu' if mode=='cpu' else 'cuda'
    if mode=='fp32':
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    model,tok=load(dev)
    front=LogMel().to(dev)
    audio=np.load(p/'dev_audio.npz')
    rows=list(csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig')))
    assert len(rows)==300
    # Shuffle to deliberately combine different durations.
    order=np.random.default_rng(659).permutation(len(rows))
    out=root/'reports/v5_decoder_audit'/f'batch_300_{mode}.csv'
    with out.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','lang','batch','device','matches_tokens','matches_text','word_errors','char_errors'])
        from src.evaluation.metrics import edit_distance
        for batch in range(30):
            g=order[batch*10:batch*10+10]
            xs=[torch.from_numpy(audio[rows[i]['id']].astype(np.float32)/32768) for i in g]
            data=torch.nn.utils.rnn.pad_sequence(xs,batch_first=True).to(dev)
            fl=feature_lengths(torch.tensor([len(x) for x in xs])).to(dev)
            ids=model.greedy_rnnt(front(data),fl)
            for i,v in zip(g,ids):
                r=rows[i]
                ref=r['reference'].strip()
                hyp=tok.decode(v).strip()
                w.writerow([i,r['lang'],batch,dev,int(v==json.loads(r['offline_ids'])),int(hyp==r['offline'].strip()),edit_distance(ref.split(),hyp.split()),edit_distance(ref,hyp)])
            f.flush()
            if batch%5==4:print((batch+1)*10,flush=True)
    results=list(csv.DictReader(out.open()))
    print('Exact',sum(int(r['matches_tokens']) for r in results))
if __name__=='__main__':run()
