import json,tarfile,re,collections,hashlib,subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
report={}
for lang in ['en','hi']:
    src=json.loads((D/(lang+'.source.json')).read_text())
    path=D/(lang+'.parquet')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==src['file']['lfs']['oid']
    rows=pq.read_table(path).to_pylist()
    count=collections.Counter()
    seen=set();rank=[]
    for r in rows:
        ss=json.loads(r['transcript'] or '[]')
        count['videos']+=1;count['seconds']+=r['length']
        count['captioned']+=bool(ss)
        last=0;signals=collections.Counter()
        for s in ss:
            a=s['start'];b=a+s['duration'];x=s['text'].strip()
            signals['segments']+=1
            signals['mixed']+=bool(re.search('[a-zA-Z]',x) and re.search('[ऀ-ॿ]',x))
            signals['word_times']+=bool(s.get('words'))
            signals['overlap_previous']+=a<last
            signals['bad_time']+=a<0 or b<=a or b>1000*(r['length']+1)
            last=b
            signals['repeated_text']+=x in seen
            seen.add(x)
        count.update(signals)
        rank.append(dict(id=r['id'],lang=lang,seconds=r['length'],**signals,training_allowed=False))
    with (D/(lang+'.review.jsonl')).open('w') as f:
        for r in sorted(rank,key=lambda r:(-r.get('mixed',0),r['id'])):print(json.dumps(r),file=f)
    audio=[]
    with tarfile.open(D/(lang+'.preview'),'r:') as a:
        while True:
            try:t=a.next()
            except tarfile.ReadError:break
            if t is None or t.offset_data+t.size>2097152:break
            if not t.name.endswith('.webm'):continue
            raw=a.extractfile(t).read()
            pcm=subprocess.run(['ffmpeg','-v','error','-i','pipe:0','-ar','16000','-ac','1','-f','f32le','pipe:1'],input=raw,stdout=subprocess.PIPE,check=True).stdout
            x=np.frombuffer(pcm,'<f4')
            assert np.isfinite(x).all()
            r=next(r for r in rows if r['id']==t.name.split('.')[0])
            audio.append(dict(id=r['id'],sha256=hashlib.sha256(raw).hexdigest(),decoded_s=len(x)/16000,listed_s=r['length'],dbfs=float(10*np.log10(np.mean(x*x)+1e-12)),rail_fraction=float(np.mean(abs(x)>=.999))))
    print(lang,dict(count),audio)
    report[lang]=dict(counts=dict(count),schema=list(rows[0]),audio=audio,approved_hours=0)
(D/'yodas.json').write_text(json.dumps(report,indent=2))
