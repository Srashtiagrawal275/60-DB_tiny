"""Offline matched Noise V2. All mixing is deterministic, training only."""
from pathlib import Path
import numpy as np
import random,json,hashlib,os
from collections import Counter,defaultdict
from v5_noise_mix import base,report,sha,rms
out=Path('hf_access_test/noise_v2')
categories={'crowd':20,'traffic':16,'household':12,'office':8,'transit':8,'music':8,'wind':4,'synthetic':4}
levels={25:12,20:24,15:24,10:16,5:4}
langs=['en','hi-en','hi']
def fast(d):return len(d['text_norm'].split())*16000>=3.5*d['n']
def select(rows):
    rng=random.Random(362502)
    todo={}
    for stage in range(3):
        for lang in langs:
            ids=[i for i in range(2400*stage,2400*(stage+1)) if rows[i]['language']==lang]
            reserved=[i for i in ids if fast(rows[i])]
            normal=[i for i in ids if not fast(rows[i])]
            rng.shuffle(normal)
            speed=rng.sample(reserved,20)
            # Use shorter segments for the scarce real crowd recordings.
            short=sorted([i for i in normal if rows[i]['n']>=32000],key=lambda i:rows[i]['n'])
            crowd=rng.sample(short[:100],14)+sorted(speed,key=lambda i:rows[i]['n'])[:6]
            rest=[i for i in speed if i not in crowd]+[i for i in normal if i not in crowd][:46]
            rng.shuffle(rest);rng.shuffle(crowd)
            cats=[c for c,q in categories.items() if c!='crowd' for _ in range(q)]
            rng.shuffle(cats)
            # Lower the chance of a competing foreground voice at the lowest SNR.
            low=rng.sample(range(20,80),4)
            snrs=[s for s,n in levels.items() if s!=5 for _ in range(n)]
            rng.shuffle(snrs)
            for j,(i,c) in enumerate(zip(crowd+rest,['crowd']*20+cats,strict=True)):
                todo[i]=(c,5 if j in low else snrs.pop())
    assert len(todo)==720
    return todo
def synthetic(n,i):
    rng=np.random.default_rng(125000+i)
    z=rng.standard_normal(n)
    if i%3:
        f=np.fft.rfftfreq(n,1/16000)
        z=np.fft.irfft(np.fft.rfft(z)/np.maximum(50,f)**((i%3)/2),n)
    return z
def main():
    plan=json.loads((report/'prepared_v1.json').read_text())
    for name in ['pilot.pcm','pilot.jsonl']:assert sha(base/name)==plan['hashes'][name]
    rows=list(map(json.loads,(base/'pilot.jsonl').read_text(encoding='utf8').splitlines()))
    raw=np.memmap(base/'pilot.pcm',dtype='<i2',mode='r')
    lib=json.loads((out/'library.json').read_text())
    pcm=np.memmap(out/'library.pcm',dtype='<i2',mode='r')
    todo=select(rows)
    use=Counter();cursor=Counter();mixes={};rng=random.Random(502)
    pool=defaultdict(list)
    for k,r in lib.items():
        if set(r['labels'])&{'Explosion','Fireworks','Applause','Cheering','Clapping','Shout'}:continue
        pool[r['category']].append(k)
    for keys in pool.values():rng.shuffle(keys)
    for i in sorted(todo,key=lambda i:-rows[i]['n']):
        cat,snr=todo[i];d=rows[i];n=d['n'];a=d['offset']
        x=raw[a:a+n].astype(float)
        if cat=='synthetic':
            k='synthetic-'+str(i);pos=0;z=synthetic(n,i)
        else:
            def priority(k):
                tags=lib[k]['labels']
                focus=any(t in tags for t in ['Mechanical_fan','Chatter','Traffic_noise_and_roadway_noise','Computer_keyboard','Train'])
                return (use[k],not focus)
            for k in sorted(pool[cat],key=priority):
                r=lib[k];pos=cursor[k]
                if pos+n>r['n'] or use[k]>=8:continue
                start=r['offset']+pos
                z=pcm[start:start+n].astype(float);z-=z.mean()
                frames=np.sqrt(np.mean(z[:len(z)//1600*1600].reshape(-1,1600)**2,axis=1))
                if rms(z)<40 or np.max(abs(z))/rms(z)>24 or np.median(frames)<.12*rms(z):continue
                cursor[k]+=n;use[k]+=1;break
            else:raise ValueError((cat,n,len(mixes),sum(rows[j]['n'] for j in todo if todo[j][0]==cat)/16000))
        z-=z.mean();z*=rms(x)/rms(z)*10**(-snr/20)
        gain=min(1.,32000/np.max(abs(x+z)))
        y=np.rint((x+z)*gain).astype('<i2')
        mixes[i]=dict(index=i,lang=d['language'],category=cat,source=k,start=pos,n=n,snr=snr,gain=float(gain),fast=fast(d),wave=y)
    with (out/'pilot.pcm.tmp').open('wb') as audio,(out/'pilot.jsonl.tmp').open('w',encoding='utf8') as metadata:
        for i,d in enumerate(rows):
            assert audio.tell()==2*d['offset']
            y=mixes[i].pop('wave') if i in mixes else raw[d['offset']:d['offset']+d['n']]
            audio.write(y.tobytes());d['digest']=hashlib.blake2b(y,digest_size=16).hexdigest()
            print(json.dumps(d,ensure_ascii=False),file=metadata)
    (out/'mixes.json.tmp').write_text(json.dumps([mixes[i] for i in sorted(mixes)],indent=2))
    for name in ['pilot.pcm','pilot.jsonl','mixes.json']:os.replace(out/(name+'.tmp'),out/name)
    print(len(use),max(use.values()))
if __name__=='__main__':main()
