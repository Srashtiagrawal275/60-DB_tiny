"""Bounded first audio sample for duplicate screening, no manifest writes."""
import io,json
import numpy as np
import soundfile as sf
from ivr_metadata import Remote,cache,pq,digest
name='train-00011-of-00099'
rr=[d for d in json.loads((cache/'strict_review.json').read_text()) if d['shard']==name]
with Remote(name) as src:
    f=pq.ParquetFile(src)
    j=f.num_row_groups-1
    g=f.metadata.row_group(j)
    start=f.metadata.num_rows-g.num_rows
    a=min(c.dictionary_page_offset or c.data_page_offset for c in [g.column(i) for i in range(g.num_columns)])
    assert 0<src.size-a<240_000_000
    with src.session.get(src.url,headers={'Range':f'bytes={a}-'},stream=True,timeout=100) as resp:
        assert resp.status_code==206 and resp.headers['Content-Range'].startswith(f'bytes {a}-')
        buf=io.BytesIO()
        buf.seek(a)
        for chunk in resp.iter_content(1024*1024):buf.write(chunk)
        assert buf.tell()==src.size
        data=pq.ParquetFile(buf).read_row_group(j,columns=['audio','normalized','verbatim'])
    samples={}
    for r in rr:
        if r['row']<start:continue
        d=data.slice(r['row']-start,1).to_pylist()[0]
        assert d['audio']['path']==r['p'] and digest(d['normalized'])==r['hashes'][1]
        x,sr=sf.read(io.BytesIO(d['audio']['bytes']),always_2d=True)
        assert abs(len(x)/sr-r['sec'])<.1 and np.isfinite(x).all()
        samples[str(r['row'])]=x.mean(axis=1).astype('float32')
        assert sr==48000
    print(len(samples),sum(map(len,samples.values()))/48000,src.size-a)
    np.savez(cache/'screen_only.npz',**samples)
