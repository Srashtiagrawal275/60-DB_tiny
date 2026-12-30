"""Offline matched noise-only treatment. Never update the reference pack."""
from pathlib import Path
import json,hashlib,random,os
import numpy as np
from collections import Counter,defaultdict
base=Path('hf_access_test/finetune_v1')
out=Path('hf_access_test/noise_v1')
p=out/'musan'
report=Path('reports/phase1')
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as src:
        for block in iter(lambda:src.read(1048576),b''):h.update(block)
    return h.hexdigest()
def rms(x):return np.sqrt(np.mean(x*x))
def run():
    plan=json.loads((report/'prepared_v1.json').read_text())
    for name in ['pilot.pcm','pilot.jsonl']:assert sha(base/name)==plan['hashes'][name]
    rows=list(map(json.loads,(base/'pilot.jsonl').read_text(encoding='utf8').splitlines()))
    assert len(rows)==7200
    pcm=np.memmap(base/'pilot.pcm',dtype='<i2',mode='r')
    library=np.memmap(p/'library.pcm',dtype='<i2',mode='r')
    rng=random.Random(3620050)
    noise=[r for r in json.loads((p/'screen.json').read_text()) if not r['speech']]
    rng.shuffle(noise)
    for r in noise:r.update(cursor=0,uses=0)
    selected={}
    for start in range(0,len(rows),240):
        for lang in ('en','hi','hi-en'):
            ids=sorted([i for i in range(start,start+240) if rows[i]['language']==lang],key=lambda i:rows[i]['n'])
            assert len(ids)==80
            indices=[rng.choice(ids[j:j+10]) for j in range(0,80,10)]
            for j,i in enumerate(indices):selected[i]=[15,20,25][(start//240*8+j)%3]
    mixes={}
    for i in sorted(selected,key=lambda i:-rows[i]['n']):
        d=rows[i];n=d['n'];snr=selected[i]
        x=pcm[d['offset']:d['offset']+n].astype(float)
        for r in sorted(noise,key=lambda a:a['uses']):
            if r['uses']>=5 or r['cursor']+n>r['n']:continue
            a=r['offset']+r['cursor']
            z=library[a:a+n].astype(float)
            z-=z.mean();level=rms(z)
            if level<25 or np.max(abs(z))/level>16:continue
            frames=rms_frames(z)
            if np.percentile(frames,10)<.05*level:continue
            z*=rms(x)/level*10**(-snr/20)
            gain=min(1.,32000/np.max(abs(x+z)))
            mixed=np.rint((x+z)*gain).astype('<i2')
            measured=20*np.log10(rms(x*gain)/rms(mixed-x*gain))
            assert abs(measured-snr)<.1
            mixes[i]=dict(index=i,lang=d['language'],source=r['path'],noise_start=r['cursor'],n=n,snr=snr,gain=gain,measured=measured,wave=mixed)
            r['cursor']+=n+1600;r['uses']+=1
            break
        else:raise ValueError(('insufficient screened noise',i,len(mixes)))
    assert len(mixes)==720
    with (out/'pilot.pcm.tmp').open('wb') as audio,(out/'pilot.jsonl.tmp').open('w',encoding='utf8') as meta:
        for i,d in enumerate(rows):
            assert audio.tell()==2*d['offset']
            x=mixes[i].pop('wave') if i in mixes else pcm[d['offset']:d['offset']+d['n']]
            audio.write(x.tobytes())
            d['digest']=hashlib.blake2b(x,digest_size=16).hexdigest()
            print(json.dumps(d,ensure_ascii=False),file=meta)
    (out/'mixes.json.tmp').write_text(json.dumps([mixes[i] for i in sorted(mixes)],indent=2))
    for name in ['pilot.pcm','pilot.jsonl','mixes.json']:os.replace(out/(name+'.tmp'),out/name)
    print('sources',len(set(m['source'] for m in mixes.values())))
def rms_frames(z):
    return np.sqrt(np.mean(z[:len(z)//1600*1600].reshape(-1,1600)**2,axis=1))
if __name__=='__main__':run()
