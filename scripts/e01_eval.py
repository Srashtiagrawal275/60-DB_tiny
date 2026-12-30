"""Decode matched panel. Share only frozen prefix and evaluate each trained stack independently."""
from e01_cache import *
from scripts.audit_v5_languages import align
from src.evaluation.metrics import edit_distance
from collections import Counter
from copy import deepcopy

def candidates(m):
    ret={'avg':m.encoder.encoders[-1]}
    for frac in [0,25,50]:
        name=f'enc{frac}'
        step=json.loads((out/(name+'.json')).read_text())['selected']
        h=deepcopy(ret['avg'])
        h.load_state_dict(torch.load(out/f'{name}_{step}.pt',map_location=next(m.parameters()).device,weights_only=True))
        ret[name]=h
    return ret

@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    heads=candidates(m)
    rows,wav,sel,test,other=panel()
    for c in conditions:
        path=out/f'{c}.json'
        if path.exists():continue
        cache=torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True)
        assert set(test)==set(cache)
        order=sorted(test,key=lambda i:len(cache[i][0]))
        records=[]
        for j in range(0,len(order),16):
            ids=order[j:j+16]
            feats=[cache[i][0].cuda() for i in ids]
            enc=[tail(m,h,z)[0] for h in heads.values() for z in feats]
            lens=torch.tensor([len(a) for a in enc],device='cuda')
            padded=torch.nn.utils.rnn.pad_sequence(enc,batch_first=True)
            state=m.init_decoder_state(len(enc),'cuda')
            hyps=m._greedy_frames(padded,lens,state,5)['hyps']
            for (name,i),seq in zip([(name,i) for name in heads for i in ids],hyps,strict=True):
                ref=rows[i]['reference'].strip()
                hyp=tok.decode(seq).strip()
                ops=Counter(a for a,*_ in align(ref.split(),hyp.split()))
                records.append(dict(i=i,arm=name,words=len(ref.split()),chars=len(ref),S=ops['S'],D=ops['D'],I=ops['I'],CE=edit_distance(ref,hyp),ids=seq))
        freeze(path.name,records)
        print(c,{name:sum(r['S']+r['D']+r['I'] for r in records if r['arm']==name) for name in heads},flush=True)

if __name__=='__main__':evaluate()
