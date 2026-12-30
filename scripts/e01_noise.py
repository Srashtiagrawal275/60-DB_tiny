"""DEMAND, Thiemann, Ito and Vincent. Authors specify CC BY-SA 3.0, metadata lists CC BY 4.0, doi:10.5281/zenodo.1227121. Extract channel 1."""
import sys,urllib.request as u,io,hashlib,zipfile,wave,json
from pathlib import Path
p=Path('reports/E01')
url='https://zenodo.org/api/records/1227121'
d=json.load(u.urlopen(url,timeout=30))
assert d['metadata']['license']['id']=='cc-by-4.0'
for k in sys.argv[1:] or 'PRESTO DWASHING OMEETING TCAR OOFFICE DKITCHEN'.split():
    dest=p/(k+'.wav')
    if dest.exists(): continue
    name=k+'_16k.zip'
    checksum=next(f['checksum'] for f in d['files'] if f['key']==name)
    for suffix in (url+'/files/'+name+'/content','https://zenodo.org/records/1227121/files/'+name+'?download=1'):
        try:
            size=next(f['size'] for f in d['files'] if f['key']==name)
            data=u.urlopen(suffix,timeout=80).read(size+1)
            assert len(data)==size
            assert 'md5:'+hashlib.md5(data).hexdigest()==checksum
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                b=z.read(next(n for n in z.namelist() if n.lower().endswith('/ch01.wav')))
            with wave.open(io.BytesIO(b)) as f:
                assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2) and f.getnframes()>1600000
            with dest.open('xb') as f:f.write(b)
            print(k,checksum,flush=True)
            break
        except Exception as e:print(k,repr(e),flush=True)


