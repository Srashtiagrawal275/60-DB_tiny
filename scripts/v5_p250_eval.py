"""Strict and Unicode-comparable evaluation for the verified final pilot artifact."""
from scripts.v5_p250_preflight import *
from src.data.packed import PackedAudio
from src.evaluation.evaluate import evaluate
from src.evaluation.metrics import edit_distance
from src.audio.features import LogMel
from src.models.zipformer2.asr_model import Zipformer2Transducer
import copy
def details(old,new):
    pairs=[]
    for a,b in zip(old,new,strict=True):
        assert all(a[k]==b[k] for k in ('id','ref','lang'))
        ref=a['ref'].split();x=a['hyp'].split();y=b['hyp'].split()
        wd=edit_distance(ref,y)-edit_distance(ref,x)
        cd=edit_distance(a['ref'],b['hyp'])-edit_distance(a['ref'],a['hyp'])
        pairs.append(dict(id=a['id'],words=len(ref),word_delta=wd,char_delta=cd,old_words=len(x),new_words=len(y),changed=x!=y))
    out={}
    for key,group in [('all',pairs),('short',[p for p in pairs if p['words']<=10]),('long',[p for p in pairs if p['words']>10])]:
        out[key]=dict(clips=len(group),word_errors_delta=sum(p['word_delta'] for p in group),char_errors_delta=sum(p['char_delta'] for p in group),
                      worse=sum(p['word_delta']>0 for p in group),better=sum(p['word_delta']<0 for p in group),
                      old_empty=sum(not p['old_words'] for p in group),new_empty=sum(not p['new_words'] for p in group),
                      old_words=sum(p['old_words'] for p in group),new_words=sum(p['new_words'] for p in group))
    out['largest_regressions']=sorted(pairs,key=lambda p:-p['word_delta'])[:5]
    return out

def main():
    torch.set_num_threads(2)
    trace=list(rows(P/'kaggle/pilot.jsonl'))
    steps=[s for s in trace if 'pilot_step' in s]
    assert [s['update'] for s in steps]==list(range(36201,36451))
    assert trace[-1]['event']=='complete' and trace[-1]['unique']==12000
    ck=P/'kaggle/model2_v5_p250_u036450.ckpt'
    assert sha(ck)==trace[-2]['sha256']
    saved=torch.load(ck,map_location='cpu',weights_only=False)
    assert saved['state']['update']==36450 and saved['state']['cursor']==250
    init=torch.load(INIT,map_location='cpu',weights_only=False)
    tok=Tokenizer.load(TOKEN);view=copy.copy(tok);view.encode=lambda s:encode(tok,s)
    m=Zipformer2Transducer(80,101,**init['meta']['preset'])
    m.load_state_dict(saved['model'],strict=True)
    m.cuda().eval();f=LogMel().cuda()
    orig=baseline();new=[]
    for i,(name,limit) in enumerate([('v1_val',120),('v1_cv27_india_dev',90)]):
        ds=PackedAudio(PD,name)
        data=evaluate(m,f,ds,view,'cuda',limit,True,'rnnt')['hyps']
        assert [(r['id'],r['ref']) for r in data]==[(r['id'],r['ref']) for r in orig[i]]
        (P/(name+'_final.json')).write_text(json.dumps(data))
        print('evaluated',name,len(data),flush=True)
        new.append(data)
    after=metrics(*new)
    check=json.loads((P/'preflight.json').read_text())['baseline']
    analysis={}
    for lang,tag in [('Hindi','hi'),('Hinglish','hi-en'),('Indian English','india'),('Peoples Speech','en')]:
        pick=lambda datasets:datasets[1] if tag=='india' else [r for r in datasets[0] if r['lang']==tag]
        analysis[lang]=details(pick(orig),pick(new))
    delta={k:{mode:{meter:after[k][mode][meter]-v[mode][meter] for meter in ['cer','wer']} for mode in ['strict','unicode_nfc']} for k,v in check.items()}
    (P/'evaluation.json').write_text(json.dumps(dict(baseline=check,final=after,delta_pp=delta,paired=analysis),indent=2))
    print('evaluation complete')
if __name__=='__main__':main()
