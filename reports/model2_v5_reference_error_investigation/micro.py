import sys, csv, json, hashlib, base64, io, wave
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path[:0]=[str(out.parents[1]/'scripts'),str(out.parents[1])]
from evaluate_v5_noise import analyze,load,torch,np,soxr,sf,Session,folder,state
def write(name,rows):
    with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audio(x):
    buf=io.BytesIO()
    with wave.open(buf,'wb') as w:
        w.setparams((1,2,16000,0,'NONE','NONE'))
        w.writeframes((np.clip(x,-1,1)*32767).astype('<i2').tobytes())
    return base64.b64encode(buf.getvalue()).decode()
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model=load()
    d=json.loads(state.read_text(encoding='utf8'))
    paired=list(csv.DictReader(open('reports/v5_noise/paired.csv')))
    assert len(paired)==len(d['order'])==23
    results=[];players={}
    for p,k in zip(paired,d['order']):
        n=int(p['clip']);assert k==d['order'][n-1]
        path=folder/(k+'.wav')
        prior=json.loads(path.with_suffix('.parity.json').read_text(encoding='utf8'))['capture']
        raw,r=sf.read(path,dtype='float32',always_2d=True)
        x=soxr.resample(raw.mean(1),r,16000,quality='HQ')
        clean,lo,hi=analyze(x)
        h=[]
        for z in [x,clean]:
            s=Session(*model,16000,1)
            for off in range(0,len(z),16000):s.feed(z[off:off+16000,None],off)
            h.append(s.finish())
        assert prior==h[0] and int(p['changed'])==int(h[0]!=h[1])
        assert round(len(raw)/r,3)==float(p['seconds']) and round(lo,2)==float(p['floor_dbfs'])
        ref=d['references'].get(k)
        status='scored' if ref else 'excluded' if k in d['references'] else 'pending'
        assert status==p['status']
        evidence={1:'User confirmed sentence in chat, prompted',2:'Check if suffix is spoken. Latin Hindi and English. Confirm script and thoda/thodi.',22:'Saved reference. Check for final sound and omitted words.'}
        results.append(dict(clip=n,id=k,path=str(path),sha256=sha(path),seconds=len(raw)/r,label='absent',candidate={1:'en',2:'hi-en',22:'en'}.get(n,'unknown'),reference=ref or '',capture=prior,filtered=h[1],changed=int(p['changed']),empty=not prior.strip(),status=status,confirmed=n==1,evidence=evidence.get(n,'No reference. Exclusion reason unknown.' if status=='excluded' else 'No saved reference.')))
        players[n]=audio(x)
    write('microphones.csv',results)
    write('human_review.csv',[dict(clip=v['clip'],id=v['id'],existing_reference=v['reference'],model_output=v['capture'],suspected_issue=v['evidence'],suggested_correction='None approved',audio_range_s='0-'+str(round(v['seconds'],3)),human_status='speaker confirmed, independent check pending' if v['confirmed'] else 'pending',reviewer='',verbatim='',language='',timestamp='',notes='') for v in results])
    with (out/'listen.html').open('x',encoding='utf8') as f:
        f.write('<meta charset=utf-8><title>Private listening panel</title><style>body{font:18px system-ui;max-width:760px;margin:auto}audio{vertical-align:middle;width:65%}p{padding:12px;background:#eef6fb}</style><h1>Microphone review</h1>Listen before reading hypotheses. Record verbatim speech, language, uncertain spans and timestamps in a copy of human_review.csv. Preserve code switches. Mark silence separately. Keep this page private.')
        for n,b in players.items():f.write(f'<p id="c{n}">Clip {n:02} &nbsp; <audio controls preload="none" src="data:audio/wav;base64,{b}"></audio></p>')
if __name__=='__main__':main()
