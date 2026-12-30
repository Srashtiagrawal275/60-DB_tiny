from static_space import *
from huggingface_hub import CommitOperationAdd
import requests,time,hashlib
page=(base.parent/'Testing-Audio/Listen.html').read_bytes()
assert page.count(b'"wav":')==9 and token.encode() not in page and b'V5Private' not in page
readme=(base/'static/README.md').read_text(encoding='utf-8-sig').split('# 60db Model 2 V5')[0]+"""# 60db Model 2 V5 sample demo

Choose Hindi, English or Hinglish. Play a sample before revealing the saved Model 2 output and dataset reference. Each sample is downloadable as a 16 kHz mono WAV. This page uses embedded audio and precomputed transcripts. It does not access the microphone or run live inference.

These nine selected clips come from the IISc Vaani development evaluation. Each output was reproduced using the FP32 50/50 average of updates 36,200 and 36,450. Examples include exact matches and errors. The full 1,714-clip Vaani evaluation measured 71.06% word accuracy. A separate 14-clip microphone test measured 35.82%. These are separate evaluations. No personal microphone audio is included here.

Previously deployed ONNX assets remain in the repository and are unused by this page. See ICEFALL-LICENSE.txt and ORT-LICENSE.txt.
"""
if sys.argv[1]=='publish':
    assert info.sha=='df9eb7be1c5ea89cbf1f1105416191e62e6b46fa',info.sha
    ops=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=v) for k,v in [('index.html',page),('README.md',readme.encode())]]
    print(api.create_commit(repo_id=repo,repo_type='space',operations=ops,parent_commit=info.sha,commit_message='Serve nine embedded Vaani examples with downloadable WAVs and verified precomputed outputs').oid,flush=True)
assert info.host=='https://60db-ai-model-2-v5-stt.static.hf.space'
for i in range(12):
    time.sleep(4)
    with requests.get(info.host+'/?samples=9',headers={'Authorization':'Bearer '+token},timeout=45,stream=True) as r:
        prefix=next(r.iter_content(12000),b'')
        if b'Listen and compare' in prefix and b'Show transcript' in prefix:
            print('Hosted sample demo verified',r.status_code,flush=True)
            break
else:raise RuntimeError('Waiting for hosted page')
s=next(s for s in api.space_info(repo,files_metadata=True).siblings if s.rfilename=='index.html')
assert (s.lfs.sha256==hashlib.sha256(page).hexdigest() if s.lfs else s.blob_id==hashlib.sha1(b'blob '+str(len(page)).encode()+b'\0'+page).hexdigest())
print('Hosted file hash matched')
