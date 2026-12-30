"""Read published file metadata only. Never extract weights into the checkout."""
import io,struct,math,sys,collections,json,gzip,hashlib
from pathlib import Path
T=Path(sys.argv[1]);D=Path(__file__).resolve().parent
meta=json.loads((T/'meta.json').read_text())
inventory={}
for f in meta['siblings']:
 if f['rfilename'].endswith('.tzf.gz') and f['rfilename'].startswith('models/'):
    name=f['rfilename'][7:-7]
    c=json.loads((T/(name+'.json')).read_bytes())
    langs=[v for k,v in c['text_config'].items() if k.startswith('lang.') and k.count('.')==1]
    inventory[name]=dict(bytes=f['size'],languages=langs,architecture=c['architecture'],sha256=f['lfs']['sha256'])
def measure(name):
    raw=gzip.decompress((T/(name+'.tzf.gz')).read_bytes());stream=io.BytesIO(raw)
    def num(n=4):return int.from_bytes(stream.read(n),'little')
    def string():return stream.read(num(2)).decode()
    def align():stream.seek(-stream.tell()%4,1)
    fmt=stream.read(4).decode()
    cfg={string():num() for _ in range(num())}
    txt={string():string() for _ in range(num())}
    numbers=collections.Counter();shapes={}
    for _ in range(num()):
        key=string();integer=num(1);dims=[num() for j in range(num(1))]
        shapes[key]=dims;count=math.prod(dims)
        if not integer:
            align();stream.seek(4*count,1);numbers['float32']+=count
        else:
            bits=num(1);g=num();half=num(1)
            total=dims[0]*math.ceil(count/dims[0]/g)*g
            stream.seek((bits*total+7)//8,1);align()
            stream.seek(total//g*(2 if half==1 else 4),1);numbers['int'+str(bits)]+=count
    assert stream.tell()<=len(raw) and 'decoder.lstm.weight_ih_l0' in shapes
    print(name,fmt,numbers,sum(numbers.values()),len(shapes),shapes['joiner.output_linear.weight'],shapes['joiner.duration_linear.weight'],len(raw)-stream.tell())
    inventory[name].update(cfg=cfg,elements=numbers,tensor_count=len(shapes),total=sum(numbers.values()),format=fmt,shapes={k:v for k,v in shapes.items() if k.startswith(('decoder','joiner'))})
for name in ['hi-mr-ur','en-ru-uk']:measure(name)
print(len(inventory),[k for k,v in inventory.items() if not v['languages']])
(D/'inventory.json').write_text(json.dumps(inventory,indent=2))
