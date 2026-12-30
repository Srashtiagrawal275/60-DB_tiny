import json,urllib.request as u,tarfile,io
from yodas_fetch import D,rev,repo,base
for l in ('hi','en'):
    path='data/'+l+'/audio/0000.tar'
    req=u.Request(base+'datasets/'+repo+'/resolve/'+rev+'/'+path,headers={'Range':'bytes=0-2097151'})
    with u.urlopen(req,timeout=45) as f:
        b=f.read(2097152)
        print(l,f.status,f.headers.get('Content-Range'),b[:64],flush=True)
        a=tarfile.open(fileobj=io.BytesIO(b),mode='r:')
        t=a.next()
        print(t.name,t.size)
        with (D/(l+'.preview')).open('xb') as out:out.write(b)
