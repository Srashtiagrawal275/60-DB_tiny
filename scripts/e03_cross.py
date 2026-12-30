"""Cross-source strict scoring, acoustic front end and original reference kept fixed."""
from e01_eval import *
from e03_holdout import inspect,samples,read
dest=root/'reports/E03'
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    h=m.encoder.encoders[-1]
    heads={'avg':h}
    for name,path in [('enc50',out/'enc50_48.pt'),('anchor',dest/'anchor_48.pt')]:
        heads[name]=deepcopy(h)
        heads[name].load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
    front=LogMel().cuda()
    prev=[]
    m.encoder.encoders[-2].register_forward_hook(lambda mod,args,y:prev.append(y))
    rr=[]
    rows=list(read(dest/'cross_source.jsonl'))
    order=sorted(range(len(rows)),key=lambda i:rows[i]['n'])
    for start in range(0,len(order),12):
        batch=order[start:start+12];zs=[]
        for i in batch:
            r=rows[i]
            assert inspect(r)['digest']==r['digest']
            f=front(torch.from_numpy(samples(r).astype('float32')/32768)[None].cuda())
            ref,ll=m.encode(f,torch.tensor([f.size(1)],device='cuda'))
            z=prev.pop()
            assert torch.equal(tail(m,h,z),ref)
            zs.append(z)
        enc=[tail(m,head,z)[0] for head in heads.values() for z in zs]
        lens=torch.tensor([len(a) for a in enc],device='cuda')
        state=m.init_decoder_state(len(enc),'cuda')
        hyps=m._greedy_frames(torch.nn.utils.rnn.pad_sequence(enc,batch_first=True),lens,state,5)['hyps']
        for (name,i),seq in zip([(name,i) for name in heads for i in batch],hyps,strict=True):
            ref=rows[i]['text'].strip();hyp=tok.decode(seq).strip()
            counts=Counter(a for a,*_ in align(ref.split(),hyp.split()))
            rr.append(dict(i=i,lang=rows[i]['language'],arm=name,words=len(ref.split()),chars=len(ref),S=counts['S'],D=counts['D'],I=counts['I'],CE=edit_distance(ref,hyp),oov=encode(tok,ref).count(1)))
    (dest/'cross_scores.json').write_text(json.dumps(rr))
    for lang in ['en','hi','hi-en']:
        for name in heads:
            a=[r for r in rr if r['arm']==name and r['lang']==lang]
            print(lang,name,sum(r['oov'] for r in a),round(100*sum(r['S']+r['D']+r['I'] for r in a)/sum(r['words'] for r in a),2))
if __name__=='__main__':run()
