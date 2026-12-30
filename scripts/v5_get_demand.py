"""Fetch two fixed DEMAND environments reserved exclusively for evaluation."""
import hashlib,json,urllib.request,zipfile,io,wave
from pathlib import Path
folder=Path(__file__).resolve().parents[1]/'data/demand_eval'
folder.mkdir(parents=True,exist_ok=True)
url='https://zenodo.org/api/records/1227121'
meta=json.load(urllib.request.urlopen(url,timeout=30))['metadata']
assert meta['license']['id']=='cc-by-4.0'
(folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
for key,md5 in [('STRAFFIC','2efa87262f272bbf9ba578088e81939c'),('PCAFETER','99927d148128254141a9417d051510bb')]:
    target=folder/(key+'_16k.zip')
    if not target.exists():
        with urllib.request.urlopen(url+'/files/'+target.name+'/content',timeout=120) as f:
            raw=f.read(125000000)
        assert hashlib.md5(raw).hexdigest()==md5
        target.write_bytes(raw)
    assert hashlib.md5(target.read_bytes()).hexdigest()==md5
    with zipfile.ZipFile(target) as z:
        name=next(n for n in z.namelist() if n.lower().endswith('/ch01.wav'))
        content=z.read(name)
    with wave.open(io.BytesIO(content),'rb') as f:
        assert f.getframerate()==16000 and f.getnchannels()==1 and f.getsampwidth()==2
        print(key,name,f.getnframes()/16000,flush=True)
    (folder/(key+'.wav')).write_bytes(content)
