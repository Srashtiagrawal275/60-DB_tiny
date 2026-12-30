"""E02 frozen enc50 calibration. Lock on selection only before held-out scoring."""
from e01_eval import *
dest=root/'reports/E02'
dest.mkdir(exist_ok=True)
def save(name,value):
    path=dest/(name+'.json')
    b=json.dumps(value,sort_keys=True).encode()
    if path.exists():assert path.read_bytes()==b
    else:path.write_bytes(b)

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    m.encoder.encoders[-1]=candidates(m)['enc50']
    front=LogMel().cuda()
    rows,wav,sel,test,other=panel()
    def decode(enc,lens,offsets):
        b=torch.tensor(offsets,device='cuda').repeat_interleave(len(enc))
        def adjust(module,args,output):
            output[:,0]+=b
        hook=m.joiner.output_linear.register_forward_hook(adjust)
        try:
            return m._greedy_frames(enc.repeat(len(offsets),1,1),lens.repeat(len(offsets)),m.init_decoder_state(len(b),'cuda'),5)['hyps']
        finally:hook.remove()
    def record(i,seq):
        ref=rows[i]['reference'].strip()
        hyp=tok.decode(seq).strip()
        ops=Counter(a for a,*_ in align(ref.split(),hyp.split()))
        return dict(i=i,arm='E02',words=len(ref.split()),chars=len(ref),S=ops['S'],D=ops['D'],I=ops['I'],CE=edit_distance(ref,hyp),ids=seq)
    offsets=[0.,-.15,-.30]
    errors=[[0,0] for _ in offsets]
    for noisy in [0,1]:
        for j in range(0,len(sel),4):
            ids=sel[j:j+4]
            waves=[torch.from_numpy(mix(wav[i],np.concatenate(other[j*3:j*3+3]),12,i) if noisy else wav[i]) for i in ids]
            f=front(torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).cuda())
            enc,ll=m.encode(f,feature_lengths(torch.tensor(list(map(len,waves)))).cuda())
            for k,seq in enumerate(decode(enc,ll,offsets)):
                r=record(ids[k%4],seq)
                errors[k//4][noisy]+=sum(r[t] for t in 'SDI')
    best=min((k for k in range(3) if errors[k][0]<=errors[0][0]),key=lambda k:sum(errors[k]))
    result=dict(offsets=offsets,errors=errors,words=sum(len(rows[i]['reference'].split()) for i in sel),chosen=offsets[best])
    save('selection',result)
    print(result,flush=True)
    if not best:return
    for c in conditions:
        cache=torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True)
        order=sorted(test,key=lambda i:len(cache[i][0]))
        records=json.loads((out/f'{c}.json').read_text())
        control={r['i']:r for r in records if r['arm']=='enc50'}
        for j in range(0,len(order),16):
            ids=order[j:j+16]
            enc=[tail(m,m.encoder.encoders[-1],cache[i][0].cuda())[0] for i in ids]
            lens=torch.tensor(list(map(len,enc)),device='cuda')
            seqs=decode(torch.nn.utils.rnn.pad_sequence(enc,batch_first=True),lens,[0.,offsets[best]])
            for k,i in enumerate(ids):
                assert seqs[k]==control[i]['ids']
                records.append(record(i,seqs[k+len(ids)]))
        save(c,records)
        print(c,flush=True)
if __name__=='__main__':run()
