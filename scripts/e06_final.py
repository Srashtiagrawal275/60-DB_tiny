"""Experimental final revision. Separate CPU model, never mutate the streaming model."""
from e06_diag import *
import e05_parallel as ep
from e03_stream_beam import BeamStream
class FinalPass:
 def __init__(self):
    self.model,self.tok=load()
    self.model.encoder.chunk_size=(-1,)
    self.front=LogMel()
 @torch.inference_mode()
 def decode(self,x):
    f=self.front(x[None])
    enc,_=self.model.encode(f,torch.tensor([f.size(1)]))
    return BeamState(self.model).advance(enc)
class RevisingStream:
 def __init__(self,model,finalizer):
    self.live=BeamStream(model);self.finalizer=finalizer;self.audio=[]
 def push(self,x,final=False):
    ids=self.live.push(x,final)
    if self.audio is not None:
        self.audio.append(x.clone())
        if self.live.samples>16000*12:self.audio=None
    if final and self.audio and self.live.samples>=16000:
        self.first_pass=ids
        return self.finalizer.decode(torch.cat(self.audio))
    return ids
def run(i):
 ep.setup();fp=FinalPass()
 scores={r['pair']:r for j in range(4) for r in read(d/f'scores{j}.jsonl') if r['part']=='test'}
 with (d/f'final{i}.jsonl').open('w') as out:
    for c in ['matched','original','speech']:
        rows=[r for r in json.loads((d/'panel.json').read_text()) if r['part']=='test'] if c=='matched' else ep.rows
        if c!='matched':old=json.loads((ep.p/f'locked_avg_{c}.json').read_text())
        for j in range(i,len(rows),4):
            r=rows[j];ref=r['text'].split()
            if c=='matched':
                x=samples(r).astype('float32')/32768
                base=edit_distance(ref,scores[r['pair']]['pred']['beam'].split())
            else:
                x=ep.wave(c,j);z=old[j]
                assert z['i']==j and hashlib.sha256(x).hexdigest()==z['pcm']
                base=sum(z[k] for k in 'SDI')
            x=torch.from_numpy(x)
            start=time.perf_counter();ids=fp.decode(x);elapsed=time.perf_counter()-start
            if j<4:
                s=RevisingStream(ep.m,fp)
                for a in x.split(320):s.push(a)
                assert s.push(x[:0],True)==ids and edit_distance(ref,ep.tok.decode(s.first_pass).split())==base
            hyp=fp.tok.decode(ids).strip()
            print(json.dumps(dict(c=c,i=j,lang=r['language'],group=r['group'],words=len(ref),wps=rate(r),base=base,final=edit_distance(ref,hyp.split()),ce=edit_distance(r['text'].strip(),hyp),chars=len(r['text'].strip()),sec=len(x)/16000,cost=elapsed,hyp=hyp)),file=out,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
