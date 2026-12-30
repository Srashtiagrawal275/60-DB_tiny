"""Verify the reserved split without decoding it. Use --score only after E05 selection is locked."""
from e05_train import records,dest
from e01_eval import *
from e03_holdout import samples
from e03_stream_beam import BeamStream
import argparse
from collections import defaultdict
def check():
    reserved=records('reserved')
    bank=np.load(p/'dev_audio.npz')
    waves=[];counts=Counter()
    for r in reserved:
        x=bank[r['id']] if r['id'].startswith('vaani:') else samples(r)
        assert len(x)==r['n'] and hashlib.blake2b(x,digest_size=16).hexdigest()==r['digest']
        waves.append(x.astype('float32')/32768)
        counts[r['language']]+=1
    assert len(set(r['digest'] for r in reserved))==240
    print(counts,'groups',len(set(r['group'] for r in reserved)),flush=True)
    return reserved,waves

@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1)
    lock=json.loads((dest/'trained.json').read_text())
    rows,xs=check()
    m,tok=load()
    layers=torch.nn.ModuleList([m.encoder.encoders[-2],m.encoder.encoders[-1],m.decoder,m.joiner])
    base=deepcopy(layers.state_dict())
    # Never select offsets or checkpoints from this panel.
    arms={'avg':0,**{n:v['selected'] for n,v in lock['arms'].items()}}
    # Prespecified matched-dose contrast at 256 regardless of the validation picks.
    matched={}
    for arm in ('repeat','diverse'):
        label=arm if arms[arm]==256 else arm+'_fixed'
        matched[arm]=label
        arms[label]=256
    testgroups={r['group'] for r in rows}
    dev=list(map(json.loads,(root/'experiments/v5/v5_dev_vaani.jsonl').open(encoding='utf8')))
    bank=np.load(p/'dev_audio.npz')
    blocked=testgroups|{r['group'] for r in csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig'))}
    sources=[bank[r['id']].astype('float32')/32768 for r in dev if r['group'] not in blocked and r['language']=='hi']
    assert len(sources)>=4
    cafe=env('PCAFETER')
    traffic=env('STRAFFIC')
    result=[]
    for name,step in arms.items():
        if name!='avg' and not step:continue
        layers.load_state_dict(base if not step else torch.load(dest/f'{name.split("_")[0]}_{step}.pt',map_location='cpu',weights_only=True))
        for c in ['original','speech','cafe','traffic','office','kitchen','fast_cafe']:
            path=dest/f'locked_{name}_{c}.json'
            if path.exists():
                result.extend(json.loads(path.read_text()))
                continue
            entries=[]
            noises={'PCAFETER':cafe,'STRAFFIC':traffic}
            for i,r in enumerate(rows):
                x=signal(c,i,xs,sources,noises) if c!='speech' else mix(xs[i],np.concatenate([sources[(i+j)%len(sources)] for j in range(4)]),10,i)
                stream=BeamStream(m)
                for j in range(0,len(x),320):stream.push(torch.from_numpy(x[j:j+320]))
                seq=stream.push(torch.empty(0),True)
                ref=r['text'].strip();hyp=tok.decode(seq).strip()
                ops=Counter(op for op,*_ in align(ref.split(),hyp.split()))
                entries.append(dict(i=i,arm=name,c=c,lang=r['language'],words=len(ref.split()),S=ops['S'],D=ops['D'],I=ops['I'],chars=len(ref),CE=edit_distance(ref,hyp)))
            with path.open('x') as f:json.dump(entries,f)
            result.extend(entries)
            print(name,c,flush=True)
    data={(r['arm'],r['c'],r['i']):r for r in result}
    with (dest/'locked_scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('arm,reference,lang,slice,n,groups,WER,CER,S,D,I,delta_pp,lo,hi'.split(','))
        comparisons=[(name,'avg') for name in dict.fromkeys(r['arm'] for r in result)]
        comparisons.append((matched['diverse'],matched['repeat']))
        for name,reference in comparisons:
            for lang in ['all']+langs:
                for c in ['original','fast','noise_pool','speech','fast_cafe','office','kitchen','cafe','traffic']:
                    ids=[i for i,r in enumerate(rows) if lang in ('all',r['language'])]
                    if c=='fast':
                        ids=[i for l in langs for i in sorted([j for j in ids if rows[j]['language']==l],key=lambda j:len(rows[j]['text'].split())/rows[j]['n'])[-20:]]
                    grouped=defaultdict(lambda:np.zeros(7))
                    for i in ids:
                        for key in (['speech','cafe','traffic','office','kitchen'] if c=='noise_pool' else ['original' if c=='fast' else c]):
                            a=data[name,key,i];b=data[reference,key,i]
                            grouped[rows[i]['group']]+=[a[k] for k in ('words','chars','S','D','I','CE')]+[sum(a[k]-b[k] for k in 'SDI')]
                    z=np.stack(list(grouped.values()))
                    n=len(z);draws=np.random.default_rng(7302).multinomial(n,np.full(n,1/n),size=5000)@z
                    lo,hi=np.percentile(100*draws[:,-1]/draws[:,0],[2.5,97.5])
                    u,v,s,d,ins,ce,delta=z.sum(0)
                    w.writerow([name,reference,lang,c,len(ids),n,100*(s+d+ins)/u,100*ce/v,100*s/u,100*d/u,100*ins/u,100*delta/u,lo,hi])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--score',action='store_true')
    if parser.parse_args().score:evaluate()
    else:check()
