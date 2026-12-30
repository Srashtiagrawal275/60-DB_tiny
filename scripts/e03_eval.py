"""Evaluate a locked matched-step stack against E01 control and unchanged V5."""
from e01_eval import *
dest=root/'reports/E03'
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    h=m.encoder.encoders[-1]
    h.load_state_dict(torch.load(dest/'anchor_48.pt',weights_only=True,map_location='cuda'))
    rows,wav,sel,test,other=panel()
    for c in conditions:
        path=dest/f'{c}.json'
        if path.exists():continue
        cache=torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True)
        assert set(test)==set(cache)
        order=sorted(test,key=lambda i:len(cache[i][0]))
        records=[r for r in json.loads((out/f'{c}.json').read_text()) if r['arm'] in ['avg','enc50']]
        for j in range(0,len(order),16):
            ids=order[j:j+16]
            enc=[tail(m,h,cache[i][0].cuda())[0] for i in ids]
            lens=torch.tensor([len(a) for a in enc],device='cuda')
            padded=torch.nn.utils.rnn.pad_sequence(enc,batch_first=True)
            state=m.init_decoder_state(len(enc),'cuda')
            hyps=m._greedy_frames(padded,lens,state,5)['hyps']
            for i,seq in zip(ids,hyps,strict=True):
                ref=rows[i]['reference'].strip()
                hyp=tok.decode(seq).strip()
                ops=Counter(a for a,*_ in align(ref.split(),hyp.split()))
                records.append(dict(i=i,arm='anchor',words=len(ref.split()),chars=len(ref),S=ops['S'],D=ops['D'],I=ops['I'],CE=edit_distance(ref,hyp),ids=seq))
        path.write_text(json.dumps(records))
        print(c,{name:sum(r['S']+r['D']+r['I'] for r in records if r['arm']==name) for name in ['avg','enc50','anchor']},flush=True)
if __name__=='__main__':main()
