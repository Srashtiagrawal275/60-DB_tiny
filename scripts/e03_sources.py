"""Only public metadata and HEAD requests. No token, agreement or corpus download."""
import urllib.request as u, json, urllib.error
def check(url):
    try:
        with u.urlopen(u.Request(url,method='HEAD'),timeout=12) as h:
            print(url,h.status,h.getheader('Content-Length'),flush=True)
    except Exception as e:print(url,type(e).__name__,getattr(e,'code',None),flush=True)
for repo in ['ai4bharat/IndicVoices','eQOURSE/multilingual-speech','ai4bharat/Svarah','Trelis/CoSHE-500']:
    try:
        with u.urlopen('https://huggingface.co/api/datasets/'+repo,timeout=12) as f:d=json.load(f)
        fs=[r['rfilename'] for r in d['siblings'] if r['rfilename'].endswith(('.parquet','.wav','.tar.gz','.zip','.flac','.mp3','.tar'))]
        print(repo,d['sha'],d.get('gated'),d.get('cardData',{}).get('license'),len(fs),flush=True)
        if fs and repo!='Trelis/CoSHE-500':check('https://huggingface.co/datasets/'+repo+'/resolve/main/'+next((f for f in fs if 'hindi' in f.lower()),fs[0]))
    except Exception as e:print(repo,type(e).__name__,getattr(e,'code',None),flush=True)
check('https://iv-release.objectstore.e2enetworks.net/dmu_release/v5_Hindi_train.tgz')
