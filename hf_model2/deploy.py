from pathlib import Path
import os,sys
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
base=Path(__file__).resolve().parent
org='60db-ai'
repo=org+'/model-2-v5-stt'
token=next(line.split('=',1)[1].strip().strip(chr(34)+chr(39)) for line in (base.parent/'.env').read_text(encoding='utf-8-sig').splitlines() if line.strip().startswith('60db_HF_TOKEN='))
assert token.startswith('hf_')
api=HfApi(endpoint='https://huggingface.co',token=token)
def main():
    me=api.whoami(token=token)
    teams=[t['name'] for t in me.get('orgs',[])]
    print('60db memberships:',[t for t in teams if '60' in t.lower()])
    assert org in teams and org=='60db-ai' and repo=='60db-ai/model-2-v5-stt'
    print('Org:',[(t.get('fullname'),t.get('roleInOrg')) for t in me['orgs'] if t['name']==org])
    spaces=[s.id for s in api.list_spaces(author=org) if s.id.lower()==repo.lower()]
    print('Existing matches',spaces)
if __name__=='__main__':
    try:main()
    except HfHubHTTPError as e:print('Hub HTTP',e.response.status_code);sys.exit(1)
    except Exception as e:print(type(e).__name__);sys.exit(1)

