import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.prefix)/'live_deps'))
import numpy as np,sounddevice as sd
for i in [1,2]:
 d=sd.query_devices(i)
 if not d['name'].startswith('Microphone'):continue
 try:
  peaks=[]
  with sd.InputStream(device=i,samplerate=44100,channels=2,dtype='float32') as stream:
   for _ in range(22):
    x,_=stream.read(4410)
    peaks.append(np.max(np.abs(np.column_stack((x,x.mean(1)))),axis=0))
  print(i,d['name'],'L R mono peaks',np.max(peaks,axis=0))
 except Exception as e:print(i,type(e).__name__,str(e)[:120])
