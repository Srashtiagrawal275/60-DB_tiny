from pathlib import Path
import sys,csv,json,hashlib,zipfile,base64,shutil
base=Path(__file__).resolve().parent
root=base.parent
sys.path[:0]=[str(root),str(Path(sys.prefix)/'live_deps')]
from src.streaming.live_v5 import load,Session,sf,torch,np
torch.set_num_threads(2)
p=root/'Testing-Audio'
p.mkdir(exist_ok=True)
(p/'Reviewed-Microphone').mkdir(exist_ok=True)
(p/'Demo-Samples').mkdir(exist_ok=True)
def rows(file):
    return list(csv.DictReader(file.open(encoding='utf-8-sig')))
def write(file,data):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(data[0]))
        w.writeheader();w.writerows(data)
labels={'en':'English','hi':'Hindi','hi-en':'Hinglish'}
c=root/'reports/model2_v5_microphone_checkpoint_comparison'
cfg=json.loads((c/'evaluation_config.json').read_text(encoding='utf8'))
local=[]
for r in rows(c/'per_recording_results.csv'):
    if r['checkpoint']!='avg':continue
    f=Path(r['path'])
    assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['input_sha256'][str(f)]
    dest=p/'Reviewed-Microphone'/('%s-%02d.wav'%(labels[r['language']],int(r['clip'])))
    if not dest.exists():shutil.copyfile(f,dest)
    assert dest.read_bytes()==f.read_bytes()
    local.append(dict(file=dest.name,reference=r['original_reference'],output=r['prediction'],seconds=r['seconds']))
assert len(local)==14
write(p/'Reviewed-Microphone'/'answers.csv',local)
a=root/'reports/model2_v5_averaged_qualification'
dev=np.load(a/'dev_audio.npz')
panel=rows(a/'paired_scores.csv')
m,t=load()
d=[]
with torch.inference_mode():
    for lang,positions in [('en',[1,1,2]),('hi',[2,1,0]),('hi-en',[0,3,0])]:
        for num,i in enumerate(positions,1):
            matches=[r for r in panel if r['lang']==lang and r['source'].startswith('vaani') and 3<float(r['seconds'])<5 and (float(r['average_WER'])==0)==(num==1) and float(r['average_WER'])<36]
            r=matches[i]
            file=p/'Demo-Samples'/(labels[lang]+'-0'+str(num)+'.wav')
            samples=dev[r['id']]
            assert samples.dtype==np.int16
            sf.write(file,samples,16000,subtype='PCM_16')
            x,sr=sf.read(file,dtype='float32',always_2d=True)
            assert np.array_equal(x[:,0],samples.astype('float32')/32768.)
            s=Session(m,t,sr,1)
            for j in range(0,len(x),997):s.feed(x[j:j+997],s.count)
            hyp=s.finish().strip()
            print(file.name,hyp==r['average'].strip(),flush=True)
            d.append(dict(file=file.name,language=labels[lang],seconds=round(len(x)/sr,2),reference=r['reference'],output=hyp))
write(p/'Demo-Samples'/'answers.csv',d)
with zipfile.ZipFile(p/'Model-2-Test-Samples.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['answers.csv']+[r['file'] for r in d]:z.write(p/'Demo-Samples'/name,name)
for r in d:r['wav']=base64.b64encode((p/'Demo-Samples'/r['file']).read_bytes()).decode()
(base/'examples.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
