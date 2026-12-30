from v6 import *
from e05_train import records,samples
from collections import Counter
import hashlib,random,shutil
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    train=ROOT/'data/manifests/model2_v5_train_manual_filtered.jsonl'
    assert sha(train)=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    pilot=records('diverse')
    reserve=records('reserved')
    dev=list(map(json.loads,(ROOT/'experiments/v5/v5_dev_vaani.jsonl').read_bytes().splitlines()))
    targets={r['id']:r for r in pilot}
    blocked={r['group'] for r in reserve+dev}
    assert len(targets)==3072 and not blocked.intersection(r['group'] for r in pilot)
    counts=Counter();hours=Counter();found=set()
    with train.open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            assert r['text']==r['text_orig']
            l=r['language'];counts[l]+=1;hours[l]+=r['n']/57600000
            if r['id'] in targets:
                assert all(r[k]==targets[r['id']][k] for k in ['text','text_orig','group','n','language','pcm_set','offset'])
                found.add(r['id'])
    assert found==set(targets)
    t=tokenizer();rng=random.Random(620)
    schedule=[]
    for i in range(64):
        sizes=[16,32,64,-1];rng.shuffle(sizes);schedule+=sizes
    lines=[]
    for i,r in enumerate(pilot):
        assert hashlib.blake2b(samples(r),digest_size=16).hexdigest()==r['digest']
        y=t.encode(r['text'])
        assert min(y)>=2 and t.decode(y)==r['text']
        assert len(y)+sum(a==b for a,b in zip(y,y[1:]))<=(((r['n']-400)//160+1-7)//2+1)//2
        row={k:r[k] for k in ['id','group','n','source','language','offset','pcm_set','digest','text_orig']}
        row.update(step=i//12+1,chunk=schedule[i//12],target=y)
        lines.append(json.dumps(row,ensure_ascii=False))
    path=D/'pilot.jsonl'
    with path.open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    result=dict(available_rows=counts,manifest_hours=hours,pilot_hours=sum(r['n'] for r in pilot)/57600000,pilot=Counter(r['language'] for r in pilot),training_audio='original',yodas=0,sha256=sha(path),tokenizer_sha256=sha(ROOT/'reports/E11/sp1024.model'),config=CFG,free_bytes=shutil.disk_usage(D).free)
    print(result)
    (D/'inputs.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
