from e01_eval import *
from e03_holdout import read,samples,base
from e03_stream_beam import BeamState
from replay_hain import target
import random,sys,re
d=root/'reports/E06'
def rate(r):return len(r['text'].split())*16000/r['n']
def plan():
 tr=[];groups=set();texts=set()
 for r in read(root/'data/manifests/model2_v5_train_manual_filtered.jsonl'):
    groups.add(r['group']);texts.add(r['text'])
    if r['source'].startswith('vaani') and target(r)==r['text']:tr.append(r)
 val=list(read(root/'experiments/v5/v5_dev_vaani.jsonl'))
 test=[dict(r,pcm_set='C:/STT-60db-data-c/packed/v3_vaani_eval') for r in read(Path('C:/STT-60db-data-c/packed/v3_vaani_eval.jsonl'))]
 blocked=groups|{r['group'] for r in val}
 rng=random.Random(606);used=set(groups);seen=set();result=[]
 dig={r['digest'] for r in csv.DictReader(open('reports/model2_v5_all_scores.csv',encoding='utf-8-sig'))}
 bank=np.load(p/'dev_audio.npz')
 for l in langs:
    def pool(rows):return [r for r in rows if r['language']==l and 32000<=r['n']<=128000 and r['text'] and r['group']]
    a,b,c=map(pool,[tr,val,test]);rng.shuffle(c)
    n=0
    for x in c:
        if x['group'] in blocked|seen or x['text'] in texts:continue
        def match(rows,dev):
            return min((r for r in rows if r['group'] not in seen and (not dev or (r['group'] not in used and r['text'] not in texts)) and abs(rate(r)-rate(x))<=.45 and abs(r['n']-x['n'])<=16000),key=lambda r:abs(r['n']-x['n'])/16000+2*abs(rate(r)-rate(x))+.2*(r.get('gender')!=x.get('gender')),default=None)
        y,z=match(a,False),match(b,True)
        if not y or not z:continue
        items=[]
        for s,r in zip(['train','dev','test'],[y,z,x]):
            pcm=bank[r['id']] if s=='dev' else samples(r)
            h=hashlib.blake2b(pcm,digest_size=16).hexdigest()
            if s!='train' and h in dig:break
            items.append(dict(r,part=s,pair=l+str(n),hash=h))
        if len(items)!=3 or len({r['hash'] for r in items})!=3:continue
        result.extend(items);seen.update(r['group'] for r in items);dig.update(r['hash'] for r in items)
        n+=1
        if n==60:break
    print(l,n,flush=True)
 assert len(seen)==len(result)
 (d/'panel.json').write_text(json.dumps(result))
@torch.inference_mode()
def run(i):
 torch.set_num_threads(1);m,t=load();f=LogMel();bank=np.load(p/'dev_audio.npz')
 chunk=m.encoder.chunk_size
 print(chunk,m.encoder.left_context_frames,flush=True)
 with (d/f'scores{i}.jsonl').open('w') as out:
    for r in json.loads((d/'panel.json').read_text())[i::4]:
        pcm=bank[r['id']] if r['part']=='dev' else samples(r)
        assert hashlib.blake2b(pcm,digest_size=16).hexdigest()==r['hash']
        x=torch.from_numpy(pcm.astype('float32')/32768);feat=f(x[None]);ll=torch.tensor([feat.size(1)])
        enc,L=m.encode(feat,ll);T=int(L[0]);assert T==enc.size(1)
        ids=encode(t,r['text']);ref=r['text'].split()
        c=m.ctc_out(enc)[0].argmax(-1).unique_consecutive().tolist()
        st=m.init_decoder_state(1,'cpu');em=[]
        for frame in enc.split(1,1):
            before=len(st['hyps'][0]);m._greedy_frames(frame,torch.ones(1,dtype=torch.long),st,5)
            em.append(len(st['hyps'][0])-before)
        g=st['hyps'][0]
        assert g==m._greedy_frames(enc,L,m.init_decoder_state(1,'cpu'),5)['hyps'][0]
        bs=BeamState(m);b=bs.advance(enc)
        m.encoder.chunk_size=(-1,)
        full=m.greedy_rnnt(feat,ll)[0]
        m.encoder.chunk_size=chunk
        pred={k:t.decode(v).strip() for k,v in dict(ctc=[j for j in c if j],greedy=g,beam=b,full=full).items()}
        oracle=min(edit_distance(ref,t.decode(list(k[bs.ctx:])).split()) for k in bs.paths)
        row=dict(pair=r['pair'],part=r['part'],lang=r['language'],T=T,U=len(ids),need=len(ids)+sum(a==b for a,b in zip(ids,ids[1:])),unk=ids.count(1),em=em,sec=len(x)/16000,wps=rate(r),ref=r['text'],pred=pred,oracle=oracle,rms=float(x.square().mean().sqrt()),rail=float((x.abs()>=.9999).float().mean()))
        print(json.dumps(row),file=out,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='plan':plan()
 else:run(int(sys.argv[1]))
