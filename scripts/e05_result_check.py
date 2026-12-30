"""Summarize immutable E05 training and validation history, plus integrity checks."""
from e05_parallel import configuration,p,conditions
from pathlib import Path
from collections import Counter
import json,hashlib,csv
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    lock=json.loads((p/'trained.json').read_text())
    arms=configuration()
    hashes={}
    lines=[]
    for name,v in lock['arms'].items():
        assert [h['step'] for h in v['history']]==[64,128,192,256]
        eligible=[h for h in v['history'] if h['val'][0]['wer']<=lock['base'][0]['wer']+.005]
        best=min(eligible,key=lambda h:sum(z['wer'] for z in h['val']),default=None)
        assert v['selected']==(best['step'] if best and sum(z['wer'] for z in best['val'])<sum(z['wer'] for z in lock['base']) else 0)
        for h in v['history']:
            f=p/f"{name}_{h['step']}.pt"
            assert json.loads(f.with_suffix('.json').read_text())==h
            hashes[f.name]=digest(f)
            lines.append([name,h['step'],h['step']==v['selected'],*h['train'],*[z['nll'] for z in h['val']],*[100*z['wer'] for z in h['val']],h['seconds'],h['peak']])
    for path in [p/'trained.json',p/'repeat.jsonl',p/'diverse.jsonl',p/'reserved.jsonl',Path('scripts/e05_train.py')]:
        hashes[path.name]=digest(path)
    ck=Path('reports/model2_v5_averaged_qualification/model2_v5_avg_36200_36450_50_50.ckpt')
    hashes[ck.name]=digest(ck)
    assert hashes[ck.name]=='bc27db348983537212610d93a23f3cc564fec4efd14fc4b7b16ca8afc5818e7a'
    print(arms)
    (p/'hashes.json').write_text(json.dumps(hashes,indent=2))
    with (p/'learning.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('arm,step,selected,train_rnnt,train_ctc,original_nll,speech_nll,original_WER,speech_WER,elapsed_s,peak_bytes'.split(','))
        w.writerow(['avg',0,'baseline','','',*[z['nll'] for z in lock['base']],*[100*z['wer'] for z in lock['base']],'',''])
        w.writerows(lines)
    if not (p/'locked_scores.csv').exists():return
    scored=list(csv.DictReader((p/'locked_scores.csv').open()))
    assert len(scored)==(len(arms)+1)*4*9
    panel=list(map(json.loads,(p/'reserved.jsonl').open(encoding='utf8')))
    ref={}
    for arm in arms:
        for c in conditions:
            data=json.loads((p/f'locked_{arm}_{c}.json').read_text())
            assert len(data)==240
            for i,r in enumerate(data):
                assert (r['arm'],r['c'],r['i'],r['lang'])==(arm,c,i,panel[i]['language'])
                assert r['pcm']==ref.setdefault((c,i),r['pcm'])
                assert r['words']==len(panel[i]['text'].split())
    print('Verified',len(arms)*len(ref),'streams')
    for r in scored:
        if r['lang']=='all' and r['slice'] in ['original','noise_pool','fast','speech','fast_cafe']:
            print(r['arm'],r['reference'],r['slice'],*[round(float(r[k]),3) for k in ('WER','CER','delta_pp','lo','hi')])
if __name__=='__main__':main()
