"""Unpaced CPU packet replay outside the 300-clip tuning groups."""
from replay_hain import root,load,np,torch,json,csv,p,time
from src.streaming.live_v5 import Session
from src.evaluation.metrics import edit_distance
from collections import Counter
from copy import deepcopy

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    m,tok=load()
    base=deepcopy(m.joiner.encoder_proj.state_dict())
    seen={r['group'] for r in csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig'))}
    rows=[]
    counts=Counter()
    for r in map(json.loads,(root/'experiments/v5/v5_dev_vaani.jsonl').open(encoding='utf8')):
        if r['group'] in seen or counts[r['language']]>=5:continue
        counts[r['language']]+=1
        seen.add(r['group'])
        rows.append(r)
    print(counts,flush=True)
    audio=np.load(p/'dev_audio.npz')
    with (root/'reports/J01_stream.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('arm,id,lang,seconds,compute_s,first_audio_s,flush_ms,parity,words,errors'.split(','))
        for arm in ('avg','clean','babble'):
            m.joiner.encoder_proj.load_state_dict(base if arm=='avg' else torch.load(root/f'reports/J01_{arm}.pt',map_location='cpu',weights_only=True))
            for r in rows:
                x=audio[r['id']].astype('float32')/32768
                sess=Session(m,tok,16000,1)
                first=None
                t=time.perf_counter()
                for i in range(0,len(x),320):
                    packet=x[i:i+320,None]
                    if sess.feed(packet,i) and first is None:first=(i+len(packet))/16000
                t1=time.perf_counter()
                hyp=sess.finish()
                end=time.perf_counter()
                feats=sess.stream.front(torch.from_numpy(x)[None])
                ids=m.greedy_rnnt(feats,torch.tensor([feats.size(1)]))[0]
                ref=r['text'].split()
                w.writerow([arm,r['id'],r['language'],len(x)/16000,end-t,first,(end-t1)*1000,int(ids==sess.stream.dec['hyps'][0]),len(ref),edit_distance(ref,hyp.split())])
            f.flush()
            print(arm,flush=True)

if __name__=='__main__':run()
