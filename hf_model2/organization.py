from deploy import *
live=org+'/model-2-v5-live'
main()
assert repo=='60db-ai/model-2-v5-stt' and live=='60db-ai/model-2-v5-live'
if sys.argv[1]=='setup':
    if not api.repo_exists(repo,repo_type='model'):
        api.create_repo(repo,repo_type='model',private=True,exist_ok=False)
    info=api.model_info(repo)
    assert info.private and info.id==repo
    print('Model private',info.sha,[s.rfilename for s in info.siblings],flush=True)
    if not api.repo_exists(live,repo_type='space'):
        try:
            api.create_repo(live,repo_type='space',space_sdk='gradio',private=True,space_hardware='cpu-basic',exist_ok=False)
        except HfHubHTTPError as e:
            print('Gradio',e.response.status_code,str(e.server_message)[:280],flush=True)
            if e.response.status_code!=402:raise
            api.create_repo(live,repo_type='space',space_sdk='static',private=True,exist_ok=False)
    info=api.space_info(live)
    assert info.private and info.id==live
    print('Space private',info.sdk,info.sha,[s.rfilename for s in info.siblings])
