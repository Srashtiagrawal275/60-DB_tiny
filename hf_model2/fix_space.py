from static_space import *
from huggingface_hub import CommitOperationAdd
assert info.sha=='5882a7f8925781e23cb4fd34b5a82c778cab0daa',info.sha
ops=[]
for name in ('index.html','app.js','worker.js'):
    data=(base/'static'/name).read_bytes()
    assert token.encode() not in data and b'importScripts(' not in data
    ops.append(CommitOperationAdd(path_in_repo=name,path_or_fileobj=data))
print(api.create_commit(repo_id=repo,repo_type='space',operations=ops,parent_commit=info.sha,commit_message='Bundle ONNX Runtime in the worker and load private assets from the page').oid)
