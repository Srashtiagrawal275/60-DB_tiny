"""Beam replay using E01's frozen prefix. Existing clean beam records serve as a regression test."""
from e01_eval import *
from e03_stream_beam import BeamState,BeamStream
dest=root/'reports/E03'
@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    m,tok=load()
    rows,wav,sel,test,other=panel()
    clean={int(r['index']):int(r['edits']) for r in csv.DictReader((root/'reports/v5_decoder_audit/panel.csv').open()) if r['method']=='beam4'}
    noises={}
    start=time.monotonic()
    for c in ['original','speech','fast_cafe','cafe','traffic','kitchen','office']:
        path=dest/f'beam_{c}.json'
        if path.exists():continue
        rr=[]
        cache=torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True)
        for k,i in enumerate(test):
            ref=rows[i]['reference'].strip()
            z=cache[i][0]
            enc=tail(m,m.encoder.encoders[-1],z)
            seq=BeamState(m).advance(enc)
            hyp=tok.decode(seq).strip()
            ops=Counter(a for a,*_ in align(ref.split(),hyp.split()))
            r=dict(i=i,words=len(ref.split()),S=ops['S'],I=ops['I'],D=ops['D'],CE=edit_distance(ref,hyp))
            if c=='original':r['historical_match']=sum(r[h] for h in 'SDI')==clean[i]
            if k in (14,74,134):
                x=signal(c,i,wav,other,noises)
                assert hashlib.sha256(x).hexdigest()==cache[i][1]
                stream=BeamStream(m)
                t=time.perf_counter()
                first=None
                for j in range(0,len(x),320):
                    if stream.push(torch.from_numpy(x[j:j+320])) and first is None:first=(j+320)/16000
                ids=stream.push(torch.empty(0),True)
                r.update(parity=seq==ids,seconds=len(x)/16000,compute=time.perf_counter()-t,first=first)
            rr.append(r)
        path.write_text(json.dumps(rr))
        print(c,sum(sum(r[h] for h in 'SDI') for r in rr),time.monotonic()-start,flush=True)
if __name__=='__main__':run()
