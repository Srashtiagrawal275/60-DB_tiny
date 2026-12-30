import os,sys,io,json,hashlib,base64,time,tempfile,subprocess,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ.update(HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',OMP_NUM_THREADS='1')
import numpy as np,torch,soundfile as sf,pyarrow.parquet as pq
from huggingface_hub import HfApi,hf_hub_download
from tokenizers import Tokenizer
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(b):return hashlib.blake2b(b,digest_size=16).hexdigest()
def infer(model,tok,batch,device):
    n=len(batch)
    wav=np.zeros((n,480000),dtype=np.float32)
    for i,(_,x,_) in enumerate(batch):wav[i,:len(x)]=x
    x=torch.from_numpy(wav).to(device)/32768
    mel=torch.from_numpy(np.frombuffer(base64.b64decode('MELDATA'),dtype='<f4').copy().reshape(80,201)).to(device)
    spec=torch.stft(x,400,160,window=torch.hann_window(400,device=device),return_complex=True)[...,:-1].abs().square()
    logs=(mel@spec).clamp_min(1e-10).log10()
    features=((torch.maximum(logs,logs.amax((1,2),keepdim=True)-8)+4)/4).cpu().numpy()
    prompts=[[tok.token_to_id('<|'+w+'|>') for w in ['startoftranscript','en' if lang=='en' else 'hi','transcribe','notimestamps']] for _,_,lang in batch]
    results=model.generate(ctranslate2.StorageView.from_array(np.ascontiguousarray(features)),prompts,beam_size=2,max_length=224,return_scores=True,return_no_speech_prob=True,suppress_blank=True,suppress_tokens=[-1])
    assert len(results)==n
    for (k,_,lang),res in zip(batch,results):
        ids=res.sequences_ids[0]
        yield [k,tok.decode(ids).strip(),round(res.scores[0],5),round(res.no_speech_prob,5),len(ids)]
def main():
    global ctranslate2
    torch.set_num_threads(1)
    ng=min(2,torch.cuda.device_count());assert ng
    print('GPUs',[torch.cuda.get_device_name(i) for i in range(ng)],flush=True)
    planfile=next(Path('/kaggle/input').rglob('plan.bin'))
    assert sha(planfile)=='PLANHASH'
    plan=json.loads(planfile.read_bytes())
    work=Path('/kaggle/working')
    root=Path(tempfile.mkdtemp())
    weights=root/'weights';weights.mkdir()
    for name,expected in WEIGHTHASH.items():
        f=Path(hf_hub_download('Systran/faster-whisper-small',name,local_dir=weights,token=False))
        assert sha(f)==expected,name
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','ctranslate2==4.6.0'],check=True)
    import ctranslate2
    tok=Tokenizer.from_file(str(weights/'tokenizer.json'))
    models=[ctranslate2.models.Whisper(str(weights),device='cuda',device_index=i,compute_type='float16') for i in range(ng)]
    for i,m in enumerate(models):list(infer(m,tok,[('test',np.zeros(16000,dtype=np.int16),'hi')],f'cuda:{i}'))
    print('Model ready',flush=True)
    repo='srashti0810/60-db-tiny';rev='7f0f00dfa351ebb6d64376111121940b2fab3d08'
    token=next(Path('/kaggle/input').rglob('hf_token.txt')).read_text().strip()
    fs=HfApi(token=token).list_repo_files(repo,repo_type='dataset',revision=rev)
    files=sorted(n for n in fs if n.startswith(('v4/pilot/','v4/rest/')) and n.endswith('.parquet'))
    assert len(files)==57
    def fetch(name):
        return hf_hub_download(repo,name,repo_type='dataset',revision=rev,cache_dir=str(root/'cache'),token=token)
    def run(i):
        done=set()
        for j in range(i,len(files),ng):
            dest=work/f'part{j:02}.jsonl'
            if dest.exists():raise FileExistsError(dest)
            rows=[]
            for block in pq.ParquetFile(downloads[j].result()).iter_batches(batch_size=128,columns=['id','audio']):
                for rid,a in zip(block.column(0).to_pylist(),block.column(1).to_pylist()):
                    k=digest(rid.encode())
                    if k not in plan:continue
                    h,lang,n=plan[k]
                    x,sr=sf.read(io.BytesIO(a['bytes']),dtype='int16')
                    assert sr==16000 and x.shape==(n,) and n<=480000 and digest(x)==h and k not in done
                    done.add(k);rows.append((k,x,lang))
            rows.sort(key=lambda r:(r[2],len(r[1])))
            tmp=dest.with_suffix('.partial')
            with tmp.open('w') as fp:
                for b in range(0,len(rows),32):
                    for rec in infer(models[i],tok,rows[b:b+32],f'cuda:{i}'):
                        print(json.dumps(rec,ensure_ascii=False,allow_nan=False),file=fp)
            tmp.rename(dest)
            print('VERIFIED_PART',j,len(rows),sha(dest),flush=True)
        return done
    with ThreadPoolExecutor(3) as dl,ThreadPoolExecutor(ng) as workers:
        downloads=[dl.submit(fetch,name) for name in files]
        sets=list(workers.map(run,range(ng)))
    assert sum(map(len,sets))==len(plan) and set.union(*sets)==set(plan)
    print('WHISPER_VERIFIED',len(plan),flush=True)
main()
