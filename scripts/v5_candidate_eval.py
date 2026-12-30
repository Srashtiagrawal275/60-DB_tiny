"""One scoring path for the frozen reference, continuation baseline and pilot checkpoints."""
from replay_hain import root,p,load,batches,LogMel,align,nasal,plain
import argparse,csv,json,torch,numpy as np,re,hashlib
from collections import Counter,defaultdict
from src.evaluation.metrics import edit_distance
from src.training.v5_r1 import INIT,checked
from scripts.m2_cleanup_proposal import text_norm
out=root/'reports/phase1'
def script(w):
    return ('L' if re.search('[A-Za-z]',w) else '')+('D' if re.search('[\u0900-\u097f]',w) else '')
MATCHED = [f'{arm}{step}' for step in range(36460,36501,10) for arm in ('clean','noise')]

@torch.inference_mode()
def model_for(stage):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    m,tok=load('cuda')
    if stage=='base':
        ck=checked(INIT,'6cc41297297801ce9b9dd7b70caddfd75a38ce2c6414a12e48784a8cdef56614')
        m.load_state_dict(ck['model'],strict=True)
    elif stage=='36450' or stage in MATCHED:
        if stage=='36450':
            ck=checked(root/'reports/model2_v5_pilot250/kaggle/model2_v5_p250_u036450.ckpt','d0e17d3f7ac8fd12dad9e0f45bff83e3074954db2ee427aa52b3d20f0ceda497')
            assert ck['state']['update']==36450 and ck['state']['cursor']==250
        else:
            arm=stage[:-5]
            folder=root/'hf_access_test/matched/output'
            name=arm+'_'+stage[-5:]+'.ckpt'
            rec=next(json.loads(l) for l in (folder/'index.jsonl').read_text().splitlines() if json.loads(l)['file']==name)
            ck=checked(folder/name,rec['sha256'])
            assert ck['state']['update']==int(stage[-5:]) and ck['state']['arm']==arm
        m.load_state_dict(ck['model'],strict=True)
    elif stage!='avg':
        ck=torch.load(root/f'hf_access_test/finetune_v1/pilot_step_{stage}.ckpt',map_location='cpu',weights_only=False)
        assert ck['state']['plan']==hashlib.sha256((out/'prepared_v1.json').read_bytes()).hexdigest()
        assert ck['state']['update']==36200+int(stage)
        m.load_state_dict(ck['model'],strict=True)
    return m,tok

@torch.inference_mode()
def evaluate(stage):
    m,tok=model_for(stage)
    front=LogMel().cuda()
    audio=np.load(p/'dev_audio.npz')
    rows=list(csv.DictReader((p/'paired_scores.csv').open(encoding='utf-8-sig')))
    assert len(rows)==1778
    totals=defaultdict(Counter)
    per=[]
    for i,r,_,ids in batches(rows,audio,m,front):
        lang=r['lang'] if r['source'].startswith('vaani') else 'extra-en'
        ref=r['reference'].strip();hyp=tok.decode(ids).strip()
        a=ref.split();b=hyp.split();ops=align(a,b)
        d=Counter(clips=1,words=len(a),chars=len(ref),char_edits=edit_distance(ref,hyp),
            edits=sum(op!='M' for op,*_ in ops),final_match=int(a[-1:]==b[-1:]),
            switches=sum(op=='S' and (script(x),script(y)) in [('L','D'),('D','L')] for op,x,y,_ in ops),
            hain=a.count(nasal),correct_hain=sum(x==y==nasal for _,x,y,_ in ops),
            false_hain=sum(x!=y==nasal for _,x,y,_ in ops),lost_mark=sum(x==nasal and y==plain for _,x,y,_ in ops),
            norm_edits=edit_distance(text_norm(ref).split(),text_norm(hyp).split()))
        d.update(op for op,*_ in ops if op!='M')
        totals[lang].update(d)
        per.append(dict(index=i,lang=lang,**d))
    assert len(set(x['index'] for x in per))==len(rows)
    for k,d in totals.items():
        d['WER']=round(100*d['edits']/d['words'],2);d['CER']=round(100*d['char_edits']/d['chars'],2)
        print(stage,k,d['WER'],d['CER'],d['correct_hain'],d['switches'],flush=True)
    (out/f'candidate_{stage}.json').write_text(json.dumps(totals,indent=2))
    (out/f'candidate_{stage}_rows.json').write_text(json.dumps(per))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',nargs='+',choices=['36450',*MATCHED,'base','avg','50','100','150'])
    for s in parser.parse_args().stage:evaluate(s)

