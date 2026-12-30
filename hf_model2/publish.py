from deploy import *
import json,hashlib
from huggingface_hub import CommitOperationAdd
def run():
    main()
    mode=sys.argv[1]
    space=base/'space'
    files={f.relative_to(space).as_posix():f for f in space.rglob('*') if f.is_file()}
    assert len(files)==23 and 'model.pt' in files
    assert all(token.encode() not in f.read_bytes() and b'Pranjal Dubey' not in f.read_bytes() for f in files.values())
    if mode=='create':
        api.create_repo(repo_id=repo,repo_type='space',space_sdk='gradio',private=True,exist_ok=False)
        print('Created',repo,flush=True)
    info=api.space_info(repo,files_metadata=True)
    assert info.id==repo and info.private
    print('Private',info.private,'stage',info.runtime.stage if info.runtime else None,'files',len(info.siblings),flush=True)
    if mode in ('create','upload'):
        assert all(s.rfilename in ('.gitattributes','README.md') for s in info.siblings)
        commit=api.create_commit(repo_id=repo,repo_type='space',operations=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=str(v)) for k,v in files.items()],parent_commit=info.sha,commit_message='Add 60db Model 2 V5 microphone and audio transcription demo')
        print('Commit',commit.oid)
    if mode=='status':
        for s in info.siblings:
            if s.rfilename=='model.pt':print('weights match',s.lfs.sha256==json.loads(files['config.json'].read_text())['weights'])
        print(info.host,info.runtime.stage if info.runtime else None)
if __name__=='__main__':
    try:run()
    except HfHubHTTPError as e:print('Hub HTTP',e.response.status_code,str(e.server_message).replace(token,'***')[:300]);sys.exit(1)
    except Exception as e:print(type(e).__name__,str(e).replace(token,'***').split('https:')[0][:200]);sys.exit(1)
