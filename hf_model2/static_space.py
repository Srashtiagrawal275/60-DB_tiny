from deploy import *
main()
if sys.argv[1]=='create':
    api.create_repo(repo_id=repo,repo_type='space',space_sdk='static',private=True,exist_ok=False)
info=api.space_info(repo,files_metadata=True)
assert info.id==repo and info.private and info.sdk=='static'
print(info.id,info.private,info.sdk,info.host,info.runtime.stage,[s.rfilename for s in info.siblings])
