from micro import *
from src.audio.features import LogMel
@torch.inference_mode()
def trace():
    torch.set_num_threads(2)
    m,tok=load()
    front=LogMel()
    rows=[];summary=[]
    for r in csv.DictReader(open(out/'microphones.csv',encoding='utf-8-sig')):
        raw,sr=sf.read(r['path'],dtype='float32',always_2d=True)
        x=soxr.resample(raw.mean(1),sr,16000)
        feat=front(torch.from_numpy(x)[None])
        events=[]
        hook=m.joiner.output_linear.register_forward_hook(lambda module,inputs,y:events.append(int(y.argmax(-1).item())))
        try: ids=m.greedy_rnnt(feat,torch.tensor([feat.size(1)]))[0]
        finally:hook.remove()
        assert [e for e in events if e]==ids
        group=[];frames=[]
        for e in events:
            if e:group.append(e)
            if not e or len(group)==5:frames.append(group);group=[]
        assert not group
        assert tok.decode(ids)==r['capture']
        power=[float(10*np.log10(1e-12+np.mean(z*z))) for z in np.array_split(x,len(frames))]
        th=max(-50,max(power)-28)
        high=empty=0
        for j,(tokens,db) in enumerate(zip(frames,power)):
            high+=db>=th;empty+=db>=th and not tokens
            rows.append(dict(clip=r['clip'],frame=j,approx_s=round(len(x)*j/len(frames)/16000,4),dbfs=round(db,2),above_threshold=db>=th,blank_only=not tokens,ids=str(tokens)))
        summary.append(dict(clip=r['clip'],frames=len(frames),emissions=len(ids),high_energy=high,high_blank_only=empty,threshold_dbfs=th))
    write('frames.csv',rows);write('frame_summary.csv',summary)
if __name__=='__main__':trace()
