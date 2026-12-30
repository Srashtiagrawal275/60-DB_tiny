"""Additional English foregrounds with English interference instead of Hindi."""
from panel import *
import subprocess,os
from concurrent.futures import ThreadPoolExecutor
def go():
    chosen=list(read(D/'panel.jsonl'))
    exclusion={r['group'] for r in chosen}
    bank=np.load(p/'dev_audio.npz')
    bg=[r for r in read(root/'experiments/v5/v5_dev_vaani.jsonl') if r['language']=='en' and r['group'] not in exclusion]
    out=D/'control';out.mkdir(exist_ok=True)
    with (out/'panel.jsonl').open('x') as f,(out/'audio.f32').open('xb') as b,(D/'audio.f32').open('rb') as src:
        for r in chosen:
            if r['lang']!='en' or r['condition']!='original':continue
            i=int(r['uid'].split('-')[0])
            src.seek(r['offset']);x=np.frombuffer(src.read(4*r['n']),dtype='<f4');assert sha(x)==r['pcm']
            other=[bg[(i+j)%len(bg)]['id'] for j in range(6)]
            z=np.concatenate([bank[k].astype('float32')/32768 for k in other])
            y=mix(x,z,10,i)
            r.update(uid=f'{i:03}-en_speech',condition='en_speech',offset=b.tell(),pcm=sha(y),background=other)
            print(json.dumps(r),file=f);b.write(y.tobytes())
    env=dict(os.environ,E08_ISO='control')
    def execute(m):
        cmd=[sys.executable,str(D/'v5.py'),m] if m in ['greedy','beam'] else ['node',str(D/'tiny.cjs'),sys.argv[1],'en',m]
        subprocess.run(cmd,env=env,check=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(execute,['greedy','beam','live','file','file1']))
if __name__=='__main__':go()
