from organization import *
from huggingface_hub import CommitOperationAdd
from huggingface_hub.utils import logging
import hashlib,json
logging.set_verbosity_error()
def commit(target,kind,files,expected):
    info=api.repo_info(target,repo_type=kind,files_metadata=True)
    assert target in [repo,live] and info.id==target and info.private
    def matched(s):
        b=files[s.rfilename]
        return hashlib.sha256(b).hexdigest()==s.lfs.sha256 if s.lfs else hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==s.blob_id
    def check(info):
        checkfiles={s.rfilename for s in info.siblings if s.rfilename in files and matched(s)}
        return checkfiles==set(files)
    if not check(info):
        assert info.sha==expected,info.sha
        ops=[]
        for name,data in files.items():
            assert token.encode() not in data and b'Pranjal Dubey' not in data and not name.endswith(('.env','.wav'))
            ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=data))
        print('Uploading',len(ops),target,flush=True)
        result=api.create_commit(repo_id=target,repo_type=kind,operations=ops,parent_commit=info.sha,commit_message='Add Model 2 V5 averaged speech recognition '+kind+' and inference files',num_threads=3)
        print(result.oid,flush=True)
        info=api.repo_info(target,repo_type=kind,files_metadata=True)
        assert info.private and check(info)
    print('Verified',target,info.sha,len(files),flush=True)
if __name__=='__main__':
    try:
        if sys.argv[1]=='model':
            path=base/'space'
            files={f.relative_to(path).as_posix():f.read_bytes() for f in path.rglob('*') if f.is_file() and f.suffix!='.pyc'}
            assert len(files)==23
            cfg=json.loads(files['config.json'])
            assert hashlib.sha256(files['model.pt']).hexdigest()==cfg['weights']
            assert hashlib.sha256(files['tokenizer.json']).hexdigest()==cfg['tokenizer']
            card=(base/'MODEL_CARD.md').read_text(encoding='utf-8-sig').replace('[Private browser demo]','[Sample gallery]').replace('[Model files](https://huggingface.co/spaces/60db-ai/model-2-v5-stt/tree/main)','[Live demo](https://huggingface.co/spaces/60db-ai/model-2-v5-live)')
            card+="""

## Run the original PyTorch inference app

This repository includes the inference-only state dictionary, configuration, tokenizer and Python source. Download the private snapshot using an authorized 60db account. In a Python 3.11 environment inside the snapshot, run the following commands.

```sh
python -m pip install -r requirements.txt
python app.py
```

Open the local Gradio address. Model weights load once at process startup and are shared across transcriptions. No training data or microphone samples are included. The linked live browser demo uses the equivalent FP32 ONNX export.
"""
            files['README.md']=card.encode()
            files['requirements.txt']+=b'\ngradio==5.50.0\n'
            commit(repo,'model',files,'abb9ca8e783521e2bed684a55d85d40b526d97c4')
        elif sys.argv[1]=='demo':
            path=base/'live'
            files={f.name:f.read_bytes() for f in path.iterdir() if f.is_file()}
            assert len(files)==13
            commit(live,'space',files,'dcd15bbf6dec9f8df48e35490dfe8960ac56cd05')
    except Exception as e:
        print(type(e).__name__,str(e).replace(token,'***').split('https:')[0][:180]);sys.exit(1)

