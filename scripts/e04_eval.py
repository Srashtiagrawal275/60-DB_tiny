"""E04 matched greedy replay. Shared encoder is frozen. Load only experimental prediction modules."""
from e01_eval import *
from e04_manifest import dest,read,inspect,samples
def selected(name,device='cuda'):
    step=json.loads((dest/(name+'.json')).read_text())['selected']
    return torch.load(dest/f'{name}_{step}.pt',weights_only=True,map_location=device)
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    front=LogMel().cuda()
    head=torch.nn.ModuleList([m.decoder,m.joiner])
    states={k:selected(k) for k in ['control','rank']}
    rows,wav,sel,test,other=panel()
    for c in conditions+['cross']:
        path=dest/f'{c}.json'
        if path.exists():continue
        if c=='cross':
            rows=list(read(root/'reports/E03/cross_source.jsonl'))
            for r in rows:
                assert inspect(r)['digest']==r['digest']
                r['reference']=r['text']
            order=sorted(range(len(rows)),key=lambda i:rows[i]['n'])
            records=[r for r in json.loads((root/'reports/E03/cross_scores.json').read_text()) if r['arm']=='avg']
        else:
            cache=torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True)
            assert set(test)==set(cache)
            order=sorted(test,key=lambda i:len(cache[i][0]))
            records=[r for r in json.loads((out/f'{c}.json').read_text()) if r['arm']=='avg']
        for j in range(0,len(order),16):
            ids=order[j:j+16]
            if c=='cross':
                waves=[torch.from_numpy(samples(rows[i]).astype('float32')/32768) for i in ids]
                f=front(torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).cuda())
                padded,lens=m.encode(f,feature_lengths(torch.tensor(list(map(len,waves)))).cuda())
            else:
                enc=[tail(m,m.encoder.encoders[-1],cache[i][0].cuda())[0] for i in ids]
                lens=torch.tensor([len(a) for a in enc],device='cuda')
                padded=torch.nn.utils.rnn.pad_sequence(enc,batch_first=True)
            for name,params in states.items():
                head.load_state_dict(params)
                state=m.init_decoder_state(len(ids),'cuda')
                hyps=m._greedy_frames(padded,lens,state,5)['hyps']
                for i,seq in zip(ids,hyps,strict=True):
                    ref=rows[i]['reference'].strip()
                    hyp=tok.decode(seq).strip()
                    ops=Counter(a for a,*_ in align(ref.split(),hyp.split()))
                    records.append(dict(i=i,arm=name,words=len(ref.split()),chars=len(ref),S=ops['S'],D=ops['D'],I=ops['I'],CE=edit_distance(ref,hyp),ids=seq))
        assert len(records)==540
        path.write_text(json.dumps(records))
        print(c,{name:sum(r['S']+r['D']+r['I'] for r in records if r['arm']==name) for name in ['avg','control','rank']},flush=True)
if __name__=='__main__':main()
