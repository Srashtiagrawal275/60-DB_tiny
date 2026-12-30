from pathlib import Path
import sys,hashlib,json,random,csv,re
D=Path(__file__).resolve().parent
root=D.parents[1]
sys.path[:0]=[str(root/'scripts'),str(root)]
from e06_diag import read,samples,rate,env,mix,np,p
from e05_reserved import check
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
    a,xs=check()
    pool=[('E05',r,x) for r,x in zip(a,xs)]
    for r in json.loads((root/'reports/E06/panel.json').read_text()):
        if r['part']=='test':
            y=samples(r)
            assert hashlib.blake2b(y,digest_size=16).hexdigest()==r['hash']
            pool.append(('E06',r,y.astype('float32')/32768))
    tr=root/'data/manifests/model2_v5_train_manual_filtered.jsonl'
    assert sha(tr.read_bytes())=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    groups=set();ids=set();texts=set()
    for r in read(tr):
        groups.add(r['group']);ids.add(r['id']);texts.add(r['text'])
    dig={r['digest'] for r in csv.DictReader(open(root/'reports/model2_v5_all_scores.csv',encoding='utf-8-sig'))}
    rng=random.Random(808);chosen=[];used=set()
    for part in ['E05','E06']:
        for l in ['en','hi','hi-en']:
            rows=[(r,x) for s,r,x in pool if part==s and r['language']==l and r['id'] not in ids and r['group'] not in groups and r['text'] not in texts and r.get('digest',r.get('hash')) not in dig and (l!='hi-en' or (re.search('[A-Za-z]',r['text']) and re.search('[\\u0900-\\u097f]',r['text'])))]
            rng.shuffle(rows)
            n=0
            for seq,limit in [([v for v in rows if rate(v[0])>=3.5],6),(sorted(rows,key=lambda v:v[0]['n']),5),(rows,18)]:
                k=0
                for r,x in seq:
                    if k==limit or n==18:break
                    if r['group'] in used or sha(x) in used or r['id'] in used:continue
                    used.update([r['group'],sha(x),r['id']]);chosen.append((part,r,x));k+=1;n+=1
            print(part,l,n,flush=True)
    bank=np.load(p/'dev_audio.npz')
    bg=[r for r in read(root/'experiments/v5/v5_dev_vaani.jsonl') if r['language']=='hi' and r['group'] not in groups|used]
    cafe=env('PCAFETER')
    rng.shuffle(chosen)
    with (D/'panel.jsonl').open('x',encoding='utf8') as f,(D/'audio.f32').open('xb') as b:
        for i,(part,r,x) in enumerate(chosen):
            other=[bg[(i+j)%len(bg)]['id'] for j in range(6)]
            z=np.concatenate([bank[k].astype('float32')/32768 for k in other])
            for c,y in [('original',x),('cafe',mix(x,cafe,10,i)),('speech',mix(x,z,10,i))]:
                q=dict(uid=f'{i:03}-{c}',id=r['id'],lang=r['language'],source=r['source'],group=r['group'],panel=part,condition=c,ref=r['text'],original_raw=r.get('raw_text'),wps=rate(r),n=len(y),offset=b.tell(),pcm=sha(y),background=other if c=='speech' else None)
                assert len(y)==r['n'] and np.isfinite(y).all()
                b.write(y.tobytes());print(json.dumps(q),file=f)
if __name__=='__main__':main()
