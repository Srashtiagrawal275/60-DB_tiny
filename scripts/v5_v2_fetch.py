from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,requests,time,sys
rev='3a3a4376162411c62b77f2702e61e675d1f8b69c'
p=Path('hf_access_test/noise_v2/fsd')
p.mkdir(parents=True,exist_ok=True)
def fetch(f):
    dest=p/Path(f).name
    if dest.exists():return
    for attempt in range(3):
        try:
            with requests.get('https://huggingface.co/datasets/yanei/fsd50k/resolve/'+rev+'/'+f,stream=True,timeout=90) as r:
                r.raise_for_status()
                h=hashlib.sha256()
                with dest.with_suffix('.part').open('wb') as fp:
                    for b in r.iter_content(1024**2):fp.write(b);h.update(b)
                if f.endswith('parquet'):
                    assert h.hexdigest()==next(a.headers['x-linked-etag'] for a in r.history if 'x-linked-etag' in a.headers).strip('"')
                dest.with_suffix('.part').replace(dest)
                print(f,dest.stat().st_size,flush=True)
                return
        except Exception:
            if attempt==2:raise
            time.sleep(2)
files=[s['rfilename'] for s in requests.get('https://huggingface.co/api/datasets/yanei/fsd50k/revision/'+rev,timeout=40).json()['siblings'] if s['rfilename'].startswith('data/dev-')]
with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,['README.md','ground_truth/dev.csv','metadata/dev_clips_info_FSD50K.json']+files[:int(sys.argv[1])]))
