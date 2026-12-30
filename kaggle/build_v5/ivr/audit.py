revision='5f4495c91d500742a58d1be2ab07d77f73c0acf8'
selection={'train-00000-of-00099': [175, 176, 177, 178, 179, 180, 181, 182, 183, 250, 251, 252, 253, 254, 255, 256, 257], 'train-00001-of-00099': [8, 9, 10, 11], 'train-00003-of-00099': [198, 199, 200], 'train-00004-of-00099': [160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174], 'train-00006-of-00099': [161, 162, 163, 164, 165, 256], 'train-00007-of-00099': [57, 58, 59, 60, 61, 62, 120, 121, 122, 123, 124, 125, 211], 'train-00008-of-00099': [74, 75, 76, 77, 121, 122, 123, 124], 'train-00009-of-00099': [35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46], 'train-00010-of-00099': [166, 167], 'train-00011-of-00099': [146, 147, 148, 149, 186, 187, 188, 189, 190, 191, 192, 193, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251], 'train-00012-of-00099': [78, 79, 80, 81, 133, 134, 135, 136, 137, 138, 139], 'train-00014-of-00099': [102, 103, 104, 105, 106, 107], 'train-00015-of-00099': [105, 106, 107, 108, 109, 150, 151, 152, 153, 154, 155, 199, 200, 201, 202, 256], 'train-00016-of-00099': [244], 'train-00017-of-00099': [182, 183, 184, 185, 186, 187, 188, 189, 190, 196, 197, 198, 199, 200], 'train-00018-of-00099': [217, 218, 219, 220, 221, 222, 223], 'train-00020-of-00099': [236], 'train-00021-of-00099': [195, 196, 197, 198, 246, 247, 248, 249, 250], 'train-00022-of-00099': [20, 21, 22, 23, 24, 28, 29, 247, 248, 249], 'train-00023-of-00099': [116, 117], 'train-00024-of-00099': [78, 79, 80, 81, 82, 83, 84, 85, 89], 'train-00075-of-00099': [99, 100, 101, 102, 103, 104]}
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
