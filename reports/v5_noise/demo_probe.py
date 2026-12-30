import json,base64,io,subprocess,csv,sys
from src.streaming.live_v5 import load,Session,np,sf,torch
from src.evaluation.metrics import edit_distance
torch.set_num_threads(3)
with torch.inference_mode():
 model=load()
 w=csv.writer(sys.stdout,lineterminator='\n')
 w.writerow(['file','tempo','snr','words','errors','matches_saved'])
 for d in json.load(open('hf_model2/examples.json',encoding='utf8')):
  x,r=sf.read(io.BytesIO(base64.b64decode(d['wav'])),dtype='float32')
  assert r==16000
  ref=d['reference'].split()
  for rate in [1,1.25]:
   y=x if rate==1 else np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-f','f32le','-ar','16000','-ac','1','-i','pipe:0','-af','atempo=1.25','-f','f32le','pipe:1'],input=x.tobytes()),dtype='float32')
   for snr in [None,15,5]:
    z=y.copy()
    if snr: z+=np.random.default_rng(42).normal(size=len(y))*np.sqrt(np.mean(y*y))*10**(-snr/20)
    z/=max(1,float(abs(z).max()))
    s=Session(*model,16000,1)
    for i in range(0,len(z),5120): s.feed(z[i:i+5120,None],i)
    h=s.finish().split()
    w.writerow([d['file'],rate,snr or 'original',len(ref),edit_distance(ref,h),int(h==d['output'].split())])

