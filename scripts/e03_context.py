"""Offline causal masks at inference. No change to production geometry."""
from e01_eval import *
dest=root/'reports/E03'
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,tok=load('cuda')
    rows,wav,sel,test,other=panel()
    front=LogMel().cuda()
    base={r['i']:r for r in json.loads((out/'original.json').read_text()) if r['arm']=='avg'}
    results=[]
    for chunk,left in [(16,128),(16,256),(32,128),(8,128)]:
        m.encoder.chunk_size=(chunk,)
        m.encoder.left_context_frames=(left,)
        order=sorted(test,key=lambda i:len(wav[i]))
        summary=Counter()
        for j in range(0,len(order),12):
            ids=order[j:j+12]
            waves=[torch.from_numpy(wav[i]) for i in ids]
            f=front(torch.nn.utils.rnn.pad_sequence(waves,batch_first=True).cuda())
            ll=feature_lengths(torch.tensor(list(map(len,waves)))).cuda()
            for i,seq in zip(ids,m.greedy_rnnt(f,ll),strict=True):
                if (chunk,left)==(16,128): assert seq==base[i]['ids']
                hyp=tok.decode(seq).split()
                ref=rows[i]['reference'].split()
                ops=Counter(op for op,*_ in align(ref,hyp))
                d=dict(i=i,chunk=chunk,left=left,lang=rows[i]['lang'],words=len(ref),S=ops['S'],D=ops['D'],I=ops['I'])
                results.append(d)
                summary[d['lang']]+=sum(d[k] for k in 'SDI')
        print(chunk,left,summary,sum(summary.values())/27.47,flush=True)
        (dest/'context.json').write_text(json.dumps(results))
if __name__=='__main__':main()
