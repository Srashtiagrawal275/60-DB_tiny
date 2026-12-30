import json, numpy as np, io, soundfile as sf, pyarrow.parquet as pq
from pathlib import Path
from huggingface_hub import hf_hub_download
import tempfile
from collections import defaultdict
from scipy.signal import resample_poly
from concurrent.futures import ThreadPoolExecutor

def check(item):
    shard,rows=item
    with tempfile.TemporaryDirectory() as tmp:
        path=hf_hub_download('ai4bharat/indicvoices_r','Hindi/'+shard+'.parquet',repo_type='dataset',revision=revision,token=token,local_dir=tmp)
        f=pq.ParquetFile(path)
        offset=0
        for j in range(f.num_row_groups):
            end=offset+f.metadata.row_group(j).num_rows
            batch=[i for i in rows if offset<=i<end]
            if batch:
                data=f.read_row_group(j,columns=['audio.bytes','duration'])
                for i in batch:
                    d=data.slice(i-offset,1).to_pylist()[0]
                    x,sr=sf.read(io.BytesIO(d['audio']['bytes']),always_2d=True)
                    assert sr==48000 and np.isfinite(x).all() and abs(len(x)/sr-d['duration'])<.1
                    y=resample_poly(x.mean(axis=1),1,3)
                    assert np.max(abs(y))>0
                    e=np.log(1e-6+np.mean(y[:len(y)//320*320].reshape(-1,320)**2,axis=1))
                    np.savez(f'{shard}_{i}.npz',env=e,seconds=len(y)/16000,peak=max(abs(y)),channels=x.shape[1])
                del data
            offset=end
        f.close()
    print(shard,len(rows),flush=True)

def main():
    global token
    key=next(iter(Path('/kaggle/input').rglob('hf_token.txt')),None)
    if key: token=key.read_text().strip()
    else:
        from kaggle_secrets import UserSecretsClient
        token=UserSecretsClient().get_secret('HF_TOKEN')
    with ThreadPoolExecutor(2) as pool:list(pool.map(check,selection.items()))
try:
    main()
    print('complete')
except Exception as exc:
    print('access or processing failure',type(exc).__name__,getattr(getattr(exc,'response',None),'status_code',None))
    raise RuntimeError('Audit stopped') from None
