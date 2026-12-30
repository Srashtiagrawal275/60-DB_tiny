from pathlib import Path
import json,urllib.request as url,hashlib,concurrent.futures
D=Path(__file__).resolve().parent
rev='0f84863482334602de47c4bfe2ff8f0b1dd25a46'
repo='espnet/yodas3.1'
base='https://huggingface.co/'
def inspect(lang):
    files=json.load(url.urlopen(base+'api/datasets/'+repo+'/tree/'+rev+'/data/'+lang+'/metadata?limit=1000',timeout=35))
    print(lang,len(files),files[0],flush=True)
    choices=[r for r in files if r['path'].endswith('.parquet') and r['size']<100000000]
    if not choices:return
    r=choices[0]
    with url.urlopen(base+'datasets/'+repo+'/resolve/'+rev+'/'+r['path'],timeout=90) as f:
        b=f.read(r['size']+1)
    assert len(b)==r['size'] and hashlib.sha256(b).hexdigest()==r['lfs']['oid']
    with (D/(lang+'.parquet')).open('xb') as out:out.write(b)
    (D/(lang+'.source.json')).write_text(json.dumps(dict(repo=repo,revision=rev,file=r)))
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(inspect,['en','hi']))
