"""Paired held-out replay. All models use identical cached transforms, no training."""
from v5_candidate_eval import model_for,root,p,out,LogMel,torch,np,csv,json,edit_distance,Counter,defaultdict
from src.data.packed import feature_lengths,duration_batches
import subprocess,soundfile as sf,sys
from concurrent.futures import ThreadPoolExecutor
rows=list(csv.DictReader((root/'reports/model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig')))
assert len(rows)==300
audio=np.load(p/'dev_audio.npz')
environments={}
for env in ['PCAFETER','STRAFFIC']:
    y,sr=sf.read(root/f'data/demand_eval/{env}.wav',dtype='float32')
    assert sr==16000 and y.ndim==1
    environments[env]=y
offsets={(int(r['index']),r['environment']):int(r['offset']) for r in csv.DictReader((root/'reports/v5_noise/demand.csv').open()) if r['snr']=='10'}
def add(x,env,i):
    a=offsets[i,env];z=environments[env][a:a+len(x)].astype(float)
    z-=z.mean();z*=np.sqrt(np.mean(x*x)/np.mean(z*z))*.1**.5
    y=x+z
    return (y/max(1,np.max(abs(y)))).astype('float32')
def speed(x):
    b=subprocess.check_output(['ffmpeg','-loglevel','error','-f','f32le','-ar','16000','-ac','1','-i','pipe:0','-af','atempo=1.25','-f','f32le','pipe:1'],input=x.tobytes())
    return np.frombuffer(b,dtype=np.float32).copy()
clean=[audio[r['id']].astype('float32')/32768 for r in rows]
with ThreadPoolExecutor(3) as pool:fast=list(pool.map(speed,clean))
@torch.inference_mode()
def evaluate(stage):
    model,tok=model_for(stage);front=LogMel().cuda()
    totals=defaultdict(Counter);records=[]
    for cond,xs in [('original',clean),('traffic10',[add(x,'STRAFFIC',i) for i,x in enumerate(clean)]),('cafe10',[add(x,'PCAFETER',i) for i,x in enumerate(clean)]),('fast125',fast),('fast_cafe10',[add(x,'PCAFETER',i) for i,x in enumerate(fast)])]:
        class D:
            items=[dict(n=len(x)) for x in xs]
            def seconds(self,i):return len(xs[i])/16000
            def __len__(self):return len(xs)
        for group in duration_batches(D(),90,False):
            wave=[torch.from_numpy(xs[i]) for i in group]
            x=front(torch.nn.utils.rnn.pad_sequence(wave,batch_first=True).cuda())
            fl=feature_lengths(torch.tensor([len(w) for w in wave])).cuda()
            enc,ll=model.encode(x,fl)
            hyps=model._greedy_frames(enc,ll,model.init_decoder_state(len(group),'cuda'),5)['hyps']
            for i,ids in zip(group,hyps,strict=True):
                r=rows[i];ref=r['reference'].strip();hyp=tok.decode(ids).strip()
                d=dict(n=1,words=len(ref.split()),chars=len(ref),edits=edit_distance(ref.split(),hyp.split()),char_edits=edit_distance(ref,hyp),final=int(ref.split()[-1:]==hyp.split()[-1:]))
                totals[cond+'_'+r['lang']].update(d)
                records.append(dict(i=i,condition=cond,lang=r['lang'],**d))
        print(stage,cond,len(records),flush=True)
    assert len(records)==1500
    for d in totals.values():
        assert d['n']==100
        d['WER']=round(d['edits']*100/d['words'],2);d['CER']=round(d['char_edits']*100/d['chars'],2)
    (out/f'stress_{stage}.json').write_text(json.dumps(totals,indent=2))
    (out/f'stress_{stage}_rows.json').write_text(json.dumps(records))
if __name__ == '__main__':
    for stage in sys.argv[1:]:evaluate(stage)

