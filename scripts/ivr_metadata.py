"""Read pinned IV-R metadata with bounded HTTP ranges. Cache no audio or plaintext."""
import hashlib, io, json, re, time, unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq

rev='5f4495c91d500742a58d1be2ab07d77f73c0acf8'
cache=Path('hf_access_test/metadata')/rev
def digest(text):
    return hashlib.sha256(' '.join(re.sub(r'[^\w\u0900-\u097f]+',' ',unicodedata.normalize('NFC',text.lower())).split()).encode()).hexdigest()

class Remote(io.RawIOBase):
    def __init__(self,name):
        import requests, huggingface_hub as hf
        self.session=requests.Session()
        self.url=f'https://huggingface.co/datasets/ai4bharat/indicvoices_r/resolve/{rev}/Hindi/{name}.parquet'
        self.session.headers.update(Authorization='Bearer '+hf.get_token())
        self.pos=0
        self.blocks=[]
        self.fetch('-65536')
    def fetch(self,interval):
        with self.session.get(self.url,headers={'Range':'bytes='+interval},stream=True,timeout=40) as r:
            if r.status_code!=206: raise ValueError(r.status_code)
            start,end,self.size=map(int,re.findall(r'\d+',r.headers['Content-Range']))
            assert end-start<3000000
            b=r.content
            assert len(b)==end-start+1
            self.blocks.append((start,b))
    def seek(self,n,whence=0):
        self.pos=[0,self.pos,self.size][whence]+n
        return self.pos
    def tell(self):return self.pos
    def readable(self):return True
    def seekable(self):return True
    def read(self,n=-1):
        pos=self.pos
        assert 0<=n<=3000000
        for start,b in self.blocks:
            if start<=pos and pos+n<=start+len(b):
                self.pos+=n
                return b[pos-start:pos-start+n]
        raise ValueError(('missing block',pos,n))
    def close(self):
        self.session.close()
        super().close()

def shard(name):
    dest=cache/(name+'.json')
    if dest.exists():return
    local=Path('hf_access_test/Hindi')/(name+'.parquet')
    cols=['speaker_id','text','normalized','verbatim','audio.path','duration','scenario']
    with local.open('rb') if local.exists() else Remote(name) as src:
        f=pq.ParquetFile(src)
        if not local.exists():
            intervals=[]
            for j in range(f.num_row_groups):
                g=f.metadata.row_group(j)
                for k in range(g.num_columns):
                    c=g.column(k)
                    if c.path_in_schema in cols:
                        a=c.dictionary_page_offset or c.data_page_offset
                        b=a+c.total_compressed_size
                        if intervals and a-intervals[-1][1]<16384: intervals[-1][1]=b
                        else: intervals.append([a,b])
            for a,b in intervals:
                if a<src.blocks[0][0]:src.fetch(f'{a}-{b-1}')
        records=[]
        for d in f.read(columns=cols,use_threads=False).to_pylist():
            records.append(dict(s=d['speaker_id'],p=d['audio']['path'],sec=d['duration'],scenario=d['scenario'],
                                hashes=[digest(d[k] or '') for k in cols[1:4]]))
        assert len(records)==f.metadata.num_rows
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(records))
        tmp.replace(dest)
        print(name,len(records),flush=True)
def run(name):
    for i in range(3):
        try:return shard(name)
        except Exception as e:
            if i==2:print(name,type(e).__name__,str(e)[:80] if isinstance(e,ValueError) else '',flush=True)
            else:time.sleep(2**i)
if __name__=='__main__':
    cache.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run,[f'{s}-{i:05}-of-{n:05}' for s,n in [('test',2),('train',99)] for i in range(n)]))
