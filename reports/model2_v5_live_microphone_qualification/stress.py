"""Unpaced callback fixture. No microphone, no file recording."""
from src.streaming.live_v5 import *
from types import SimpleNamespace
torch.set_num_threads(2)
m,tok=load()
proc=psutil.Process()
src=np.load(CK.parent/"dev_audio.npz")
s=Session(m,tok,16000,1)
inbox=Inbox(16000,1)
stamp=SimpleNamespace(inputBufferAdcTime=0)
checkpoints=[]
proc.cpu_percent()
for key in src.files:
    x=src[key].astype(np.float32)[:,None]/32768
    for j in range(0,len(x),2048):
        a=x[j:j+2048][:9600000-s.count]
        inbox.receive(a,len(a),stamp,None)
        start,block=inbox.q.get_nowait()
        s.feed(block,start)
        if len(checkpoints)<4 and s.count>=16000*[30,120,300,600][len(checkpoints)]:
            checkpoints.append(dict(audio_seconds=s.count/16000,elapsed=clock()-s.start,
                cpu_percent=proc.cpu_percent(),rss=proc.memory_info().rss,peak=s.peak))
            print(checkpoints[-1],flush=True)
        if s.count==9600000:break
    if s.count==9600000:break
s.finish()
assert s.count==s.stream.samples==inbox.frames==9600000 and s.peak<7440
with Path(__file__).with_name("stress.json").open("x") as f:
    json.dump(dict(unpaced=True,milestones=checkpoints,metrics=s.metrics()),f,indent=2)
