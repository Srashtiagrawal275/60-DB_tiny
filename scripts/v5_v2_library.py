"""Build a training-only, per-file CC0 FSD50K library from the pinned Opus mirror."""
from pathlib import Path
from collections import Counter
import hashlib,json,csv,io
import numpy as np, soundfile as sf, pyarrow.parquet as pq
root=Path('hf_access_test/noise_v2')
p=root/'fsd'
taxonomy={
'crowd':{'Chatter','Crowd'},
'traffic':{'Traffic_noise_and_roadway_noise','Car_passing_by','Car','Bus','Truck'},
'household':{'Mechanical_fan','Dishes_and_pots_and_pans','Sink_(filling_or_washing)','Water_tap_and_faucet','Microwave_oven'},
'office':{'Typing','Computer_keyboard','Printer'},
'transit':{'Train','Subway_and_metro_and_underground','Walk_and_footsteps'},
'wind':{'Wind'},
'music':{'Music'}}
def sha(b):return hashlib.sha256(b).hexdigest()
def build():
    meta=json.loads((p/'dev_clips_info_FSD50K.json').read_text(encoding='utf8'))
    wanted={}
    for r in csv.DictReader((p/'dev.csv').open()):
        k=r['fname'];m=meta[k];tags=set(r['labels'].split(','))
        if r['split']!='train' or m['license']!='http://creativecommons.org/publicdomain/zero/1.0/':continue
        if tags & {'Child_speech_and_kid_speaking','Speech_synthesizer','Singing','Screaming','Gunshot_and_gunfire'}:continue
        cat=next((c for c,v in taxonomy.items() if tags&v),None)
        if not cat or ('Speech' in tags and cat!='crowd'):continue
        if cat=='music' and not tags.intersection({'Piano','Guitar','Electric_guitar','Acoustic_guitar','Drum_kit'}):continue
        wanted[k]=dict(id=k,category=cat,labels=sorted(tags),license=m['license'],uploader=m['uploader'])
    h=np.sinc(np.arange(-60,61)*.30)*np.kaiser(121,8.6);h/=h.sum()
    seen={sha(sf.read(f,dtype='int16')[0].astype('<i2').tobytes()) for f in Path('data/demand_eval').glob('*.wav')}
    assert len(seen)==2
    seen.update(r['hash'] for r in json.loads(Path('hf_access_test/noise_v1/musan/library.json').read_text()))
    records={};files=sorted(p.glob('dev-*.parquet'));assert len(files)==36
    with (root/'library.pcm').open('wb') as dest:
        for f in files:
            for b in pq.ParquetFile(f).iter_batches(batch_size=128):
                for j,name in enumerate(b.column(1).to_pylist()):
                    k=Path(name).stem.split('_')[0]
                    if k not in wanted or k in records:continue
                    x,sr=sf.read(io.BytesIO(b.column(0)[j].as_py()),always_2d=True)
                    assert sr==48000
                    if len(x)<sr*2:continue
                    x=np.convolve(x.mean(axis=1),h,mode='same')[::3];x-=x.mean()
                    if not np.isfinite(x).all() or x.std()<.0008 or max(abs(x.min()),abs(x.max()))/x.std()>25:continue
                    pcm=np.rint(x*(30000/np.max(abs(x)))).astype('<i2').tobytes()
                    digest=sha(pcm)
                    if digest in seen:continue
                    seen.add(digest)
                    records[k]=dict(wanted[k],n=len(x),offset=dest.tell()//2,sha256=digest)
                    dest.write(pcm)
    (root/'library.json').write_text(json.dumps(records))
    print(Counter(v['category'] for v in records.values()))
    print({k:round(sum(d['n'] for d in records.values() if d['category']==k)/16000) for k in taxonomy})
if __name__=='__main__':build()
