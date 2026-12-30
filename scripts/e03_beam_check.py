"""Cross-source beam and packet verification for the unchanged model."""
from e01_eval import *
from e03_holdout import read,samples
from e03_stream_beam import BeamState,BeamStream
dest=root/'reports/E03'
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    m,tok=load()
    rows=list(read(dest/'cross_source.jsonl'))
    front=LogMel()
    results=[]
    start=time.monotonic()
    base={r['i']:r for r in json.loads((dest/'cross_scores.json').read_text()) if r['arm']=='avg'}
    for i,r in enumerate(rows):
        x=torch.from_numpy(samples(r).astype('float32')/32768)
        f=front(x[None])
        enc,ll=m.encode(f,torch.tensor([f.size(1)]))
        seq=BeamState(m).advance(enc)
        a=r['text'].split()
        d=edit_distance(a,tok.decode(seq).split())
        b=sum(base[i][k] for k in 'SDI')
        item=dict(i=i,lang=r['language'],words=len(a),beam=d,greedy=b)
        if i%10==0:
            t=time.perf_counter()
            stream=BeamStream(m)
            first=None
            for j in range(0,len(x),320):
                if stream.push(x[j:j+320]) and first is None:first=(j+320)/16000
            ids=stream.push(x[:0],True)
            item.update(parity=ids==seq,seconds=len(x)/16000,compute=time.perf_counter()-t,first=first)
        results.append(item)
        if (i+1)%30==0:
            (dest/'beam_cross.json').write_text(json.dumps(results))
            print(i+1,time.monotonic()-start,flush=True)
if __name__=='__main__':run()
