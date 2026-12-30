"""Matched dose comparison using immutable E05 waveforms and control token hashes."""
import sys,json,hashlib,time,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
P=D.parent/'E05'
sys.path[:0]=[str(D.parents[1]/'scripts'),str(D.parents[1]),str(Path(sys.prefix)/'live_deps')]
import e05_parallel as e
conditions=['original','speech','cafe']
def load(c,arm):
    return json.loads((P/f'locked_{arm}_{c}.json').read_text())
def init():
    e.setup()
    assert e.m.encoder.chunk_size==(16,) and e.m.encoder.left_context_frames==(128,)
def verify():
    init()
    with e.torch.inference_mode():
        for a,n in [('avg',0),('diverse',256)]:
            e.set_model(a,n)
            for c in conditions:
                stored=load(c,a)
                for i in (0,80,160):
                    v=e.one(a,c,i,e.wave(c,i),True)
                    assert v['parity'] and all(v[k]==stored[i][k] for k in ('pcm','tokens','S','D','I','CE'))
    print('18/18 V5 and fixed control token hashes, scores, PCM and streaming parity match')
def run(job):
    c,j=job
    out=D/f'{c}_{j}.json'
    if out.exists():return
    e.p=D/'replay'
    with e.torch.inference_mode():
        e.set_model('dynamic',256)
        data=[e.one('dynamic',c,i,e.wave(c,i),j==0) for i in range(j,len(e.rows),24)]
    assert all(r.get('parity',True) for r in data)
    with out.open('x') as f:json.dump(data,f)
def summarize():
    import numpy as np
    rows=list(map(json.loads,(P/'reserved.jsonl').read_bytes().splitlines()))
    data={}
    for c in conditions:
        for a in ['avg','diverse','dynamic']:
            vs=load(c,a) if a!='dynamic' else sum([json.loads((D/f'{c}_{j}.json').read_text()) for j in range(24)],[])
            assert len(vs)==240 and sorted(r['i'] for r in vs)==list(range(240))
            for v in vs:
                i=v['i'];r=rows[i]
                assert v['lang']==r['language'] and v['words']==len(r['text'].split())
                data[c,i,a]=v
                assert v['pcm']==data[c,i,'avg']['pcm']
    with (D/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('condition lang arm clips groups WER CER S D I delta_vs_fixed lo hi delta_vs_V5 lo_V5 hi_V5'.split())
        for c in conditions+['fast_original','three_views']:
            for lang in ['all','en','hi','hi-en']:
                ids=[i for i,r in enumerate(rows) if lang in ('all',r['language']) and (c!='fast_original' or len(r['text'].split())*16000>=3.5*r['n'])]
                if not ids:continue
                groups=sorted({rows[i]['group'] for i in ids});n=len(groups)
                weights=np.random.default_rng(7302).multinomial(n,np.full(n,1/n),size=5000)
                results={}
                for a in ['avg','diverse','dynamic']:
                    z=np.zeros((n,6))
                    for i in ids:
                        for cond in (conditions if c=='three_views' else [c.replace('fast_','')]):
                            r=data[cond,i,a]
                            z[groups.index(rows[i]['group'])]+=[r[k] for k in ['words','chars','S','D','I','CE']]
                    x,y,s,d,h,ce=z.sum(0)
                    draws=weights@z
                    wer=100*(s+d+h)/x
                    results[a]=wer,100*draws[:,2:5].sum(1)/draws[:,0]
                    vals=[c,lang,a,len(ids),n,wer,100*ce/y,100*s/x,100*d/x,100*h/x]
                    for b in ['diverse','avg']:
                        if a=='dynamic':vals.extend([wer-results[b][0],*np.percentile(results[a][1]-results[b][1],[2.5,97.5])])
                        else:vals.extend(['']*3)
                    w.writerow(vals)
                    if lang=='all':print(c,a,round(wer,2),flush=True)
if __name__=='__main__':
    if '--verify' in sys.argv:verify()
    else:
        assert json.loads((P/'trained.json').read_text())['arms']['diverse']['selected']==256
        assert json.loads((D/'replay/trained.json').read_text())['arms']['dynamic']['history'][-1]['step']==256
        with ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
            for i,_ in enumerate(pool.map(run,[(c,j) for c in conditions for j in range(24)])):
                if i%12==11:print(i+1,'of 72 shards',flush=True)
        summarize()
