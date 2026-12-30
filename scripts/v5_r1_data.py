"""V5 r1 target policy, complete CTC ledger and paired reference scoring."""
import csv, json, hashlib
from collections import Counter, defaultdict
from pathlib import Path
from scripts.m2_cleanup_proposal import text_norm, EVAL_SETS, PD, ROOT
from src.text.tokenizer import Tokenizer
from src.evaluation.metrics import cer, wer
from src.data.packed import feature_lengths
from src.models.zipformer2.asr_model import Zipformer2Transducer
import torch
TRAIN=ROOT/'data/manifests/model2_v5_train_manual_filtered.jsonl'
R=ROOT/'reports'
TOKEN=ROOT/'tokenizers/cp_test4_v1.json'
def target(d):
    norm=text_norm(d['text_orig'])
    if norm!=d['text_norm'] or d['text']!=d['text_orig']:
        raise ValueError(d['id'])
    return norm

def metrics(rows):
    # Leave every hypothesis verbatim, even for spelling variants.
    out={}
    for lang in sorted({d['lang'] for d in rows})+['all']:
        part=[d for d in rows if lang=='all' or d['lang']==lang]
        pred=[d['hyp'] for d in part]
        out[lang]={}
        for key,fn in [('strict',str),('reference_norm',text_norm)]:
            ref=[fn(d['ref']) for d in part]
            out[lang][key]=[len(ref),cer(ref,pred),wer(ref,pred)]
    return out

def reason(ids,T):
    repeats=sum(a==b for a,b in zip(ids,ids[1:]))
    return (len(ids),repeats,len(ids)+repeats,'empty' if not ids else 'target_gt_T' if len(ids)>T else 'repeat_gap' if len(ids)+repeats>T else 'feasible')

def rows(p):
    with open(p,encoding='utf8') as f:
        for line in f:yield json.loads(line)

def main():
    assert hashlib.sha256(TRAIN.read_bytes()).hexdigest()=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    tok=Tokenizer.load(TOKEN)
    held=[set() for _ in range(4)]
    def keys(d):return d['id'],d['group'],d['text'],text_norm(d['text'])
    for p in [PD/(n+'.jsonl') for n in EVAL_SETS]+[ROOT/'experiments/v5/v5_dev_vaani.jsonl']:
        for d in rows(p):
            for a,b in zip(held,keys(d)):a.add(b)
    ns=torch.tensor([d['n'] for d in rows(TRAIN)])
    # output_lengths only uses the supplied feature lengths.
    lengths=Zipformer2Transducer.output_lengths(None,feature_lengths(ns)).tolist()
    stats=defaultdict(Counter); seen=set()
    with open(R/'v5_r1_ctc.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['id','source','language','samples','frames']+[a+'_'+b for a in ['old','norm'] for b in ['tokens','adjacent','minimum','reason']])
        for d,T in zip(rows(TRAIN),lengths,strict=True):
            assert d['id'] not in seen and not any(b in a for a,b in zip(held,keys(d)))
            seen.add(d['id']); t=target(d); ids=tok.encode(t)
            assert T>0 and ids and min(ids)>1 and max(ids)<101 and tok.decode(ids)==t
            old=reason(tok.encode(d['text']),T);new=reason(ids,T)
            w.writerow([d['id'],d['source'],d['language'],d['n'],T,*old,*new])
            for g in ['all',d['language'],d['source']]:
                stats[g]['old_'+old[-1]]+=1; stats[g]['norm_'+new[-1]]+=1
                stats[g]['changed']+=t!=d['text']
    print(len(seen),ns.sum().item()/57600000,stats['all'],flush=True)
    report={'counts':stats,'vocab':len(tok),'samples':ns.sum().item()}
    for split in ['val','india']:
        report[split]=metrics(json.loads((R/f'v5_readiness_{split}.json').read_text()))
    (R/'v5_r1_data.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
