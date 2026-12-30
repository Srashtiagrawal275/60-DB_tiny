from train import *
from scripts.audit_v5_languages import align
import csv,collections
from src.streaming.v5_r1 import V5Stream
@torch.inference_mode()
def evaluate(name):
    import e05_parallel as e
    e.setup()
    m,t=build(name)
    path=OUT/f'{name}_256.pt'
    state=torch.load(path,weights_only=True,map_location='cpu')
    assert state['name']==name and state['step']==256
    m.load_state_dict(state['model']);del state
    m.eval().cuda()
    front=LogMel().cuda()
    conditions=['original','speech','cafe']
    refs=[json.loads((ROOT/f'reports/E05/locked_avg_{c}.json').read_bytes()) for c in conditions]
    assert not {r['group'] for r in inputs()}&{r['group'] for r in e.rows}
    start=time.time()
    with (OUT/f'pred_{name}.jsonl').open('x',encoding='utf8') as out:
        for i,r in enumerate(e.rows):
            waves=[e.wave(c,i) for c in conditions]
            pcm=[hashlib.sha256(x).hexdigest() for x in waves]
            assert all(h==refs[j][i]['pcm'] for j,h in enumerate(pcm))
            x=torch.tensor(np.stack(waves),device='cuda')
            f=front(x)
            enc,ll=m.encode(f,torch.full((3,),f.size(1),device='cuda'))
            seq=m._greedy_frames(enc,ll,m.init_decoder_state(3,'cuda'),5)['hyps']
            init=m.init_decoder_state(3,'cuda')
            first=m.joiner.output_linear(torch.tanh(m.joiner.encoder_proj(enc)+init['dproj'][:,None,:]))
            margin=(first[:,:,0]-first[:,:,1:].amax(-1)).amin(-1).tolist()
            pblank=first.softmax(-1)[:,:,0].mean(-1).tolist()
            ct=m.ctc_out(enc).argmax(-1)
            if i%40==0:
                s=V5Stream(m)
                for packet in x[0].split(320):s.push(packet)
                s.push(x[0,:0],True)
                assert seq[0]==s.dec['hyps'][0]
            for j,c in enumerate(conditions):
                ref=r['text'].strip()
                hyp=t.decode(seq[j]).strip()
                ctc=t.decode([k for k in ct[j].unique_consecutive().tolist() if k])
                ops=collections.Counter(z[0] for z in align(ref.split(),hyp.split()))
                z=dict(blank_min_margin=margin[j],mean_start_blank=pblank[j],id=r['id'],lang=r['language'],group=r['group'],condition=c,ref=ref,hyp=hyp,ctc=ctc,pcm=pcm[j],n=len(waves[j]),S=ops['S'],D=ops['D'],I=ops['I'],CE=edit_distance(ref,hyp),ctc_WE=edit_distance(ref.split(),ctc.split()))
                print(json.dumps(z,ensure_ascii=False),file=out)
            if i%40==39:print(name,i+1,time.time()-start,flush=True)
def summarize():
    p,q=([json.loads(x) for x in (OUT/f'pred_{k}.jsonl').read_bytes().splitlines()] for k in ['char','sub'])
    assert len(p)==len(q)==720 and all(all(r[k]==s[k] for k in ['id','ref','pcm','condition','group']) for r,s in zip(p,q))
    lines=[]
    for c in ['original','speech','cafe','fast','overall']:
        for l in ['all','en','hi','hi-en']:
            groups=collections.defaultdict(lambda:np.zeros((2,9)))
            for j,rs in enumerate([p,q]):
                for r in rs:
                    w=len(r['ref'].split())
                    if l not in ('all',r['lang']):continue
                    if c=='fast':
                        if r['condition']!='original' or w*16000/r['n']<3.5:continue
                    elif c not in ('overall',r['condition']):continue
                    groups[r['group']][j]+=[w,len(r['ref']),r['S'],r['D'],r['I'],r['CE'],not r['hyp'],1,r['ctc_WE']]
            n=len(groups)
            if not n:continue
            mat=np.stack(list(groups.values()))
            draws=np.random.default_rng(620).multinomial(n,np.ones(n)/n,5000)@mat.reshape(n,-1)
            draws=draws.reshape(-1,2,9)
            wer=100*draws[:,:,2:5].sum(2)/draws[:,:,0]
            lo,hi=np.percentile(wer[:,1]-wer[:,0],[2.5,97.5])
            for k,(w,h,s,d,i,ce,empty,count,ct) in zip(['char','sub'],mat.sum(0)):
                lines.append(dict(condition=c,language=l,arm=k,clips=count,groups=n,wer=100*(s+d+i)/w,cer=100*ce/h,empty=empty,S=s,D=d,I=i,aux_ctc_wer=100*ct/w,sub_minus_char_lo=lo,sub_minus_char_hi=hi))
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=lines[0]);w.writeheader();w.writerows(lines)
if __name__=='__main__':
    if sys.argv[1]=='score':summarize()
    else:evaluate(sys.argv[1])
