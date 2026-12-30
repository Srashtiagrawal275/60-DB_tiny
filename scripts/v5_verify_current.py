from replay_hain import torch,load,LogMel,np,json,Path
from src.data.packed import feature_lengths
import wave
p=Path('hf_access_test/v5_verify')
rows=json.loads((p/'panel.json').read_text())
torch.set_num_threads(1)
with torch.inference_mode(),(p/'current.jsonl').open('w') as out:
    m,t=load('cuda');front=LogMel().cuda()
    for i,d in enumerate(rows):
        with wave.open(str(p/f'{i}.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float32')/32768
        feats=front(torch.from_numpy(x)[None].cuda())
        enc,ll=m.encode(feats,feature_lengths(torch.tensor([len(x)])).cuda())
        hyp=m._greedy_frames(enc,ll,m.init_decoder_state(1,'cuda'),5)['hyps'][0]
        c=m.ctc_out(enc)[0,:int(ll[0])].argmax(-1).unique_consecutive().tolist()
        print(json.dumps(dict(i=i,id=d['id'],hyp=t.decode(hyp),ctc=t.decode([v for v in c if v]))),file=out,flush=True)
