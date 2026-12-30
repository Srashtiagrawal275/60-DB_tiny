"""Screen continuous FreeSound backgrounds for speech. Use the isolated audit environment."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path('hf_access_test/audit_deps').resolve()))
import numpy as np
from faster_whisper.vad import get_speech_timestamps,VadOptions
p=Path('hf_access_test/noise_v1/musan')
rows=json.loads((p/'library.json').read_text())
pcm=np.memmap(p/'library.pcm',dtype='<i2',mode='r')
for i,r in enumerate(rows):
    x=pcm[r['offset']:r['offset']+r['n']].astype('float32')/32768
    x=x-x.mean()
    x/=max(.001,float(np.max(np.abs(x))))
    r['speech']=get_speech_timestamps(x,VadOptions(threshold=.35,min_speech_duration_ms=100,speech_pad_ms=300))
    if i%100==0:print(i,flush=True)
(p/'screen.json').write_text(json.dumps(rows))
print('no speech detected',sum(not r['speech'] for r in rows))
