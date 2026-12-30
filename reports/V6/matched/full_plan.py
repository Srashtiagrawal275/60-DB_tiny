"""Build batches without creating copies of audio or transcripts. No YODAS accepted."""
from train import *
from e03_holdout import base
import collections
path=ROOT/'data/manifests/model2_v5_train_manual_filtered.jsonl'
def plan():
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    assert h=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    rng=random.Random(621)
    bylen=collections.defaultdict(list)
    metadata=[]
    with path.open('rb') as src:
        while True:
            pos=src.tell();line=src.readline()
            if not line:break
            r=json.loads(line)
            assert r['text']==r['text_orig'] and r['text']
            bylen[math.ceil(r['n']/8000)].append(len(metadata))
            metadata.append((pos,r['n'],len(r['text_orig'])))
    batches=[]
    for halfsec in sorted(bylen):
        # Limit padded seconds per encoder graph. Scale the batch on longer recordings.
        size=min(12,math.floor(120/halfsec))
        ids=bylen[halfsec];rng.shuffle(ids)
        for j in range(0,len(ids),size):
            batches.append(ids[j:j+size])
    rng.shuffle(batches)
    assert sorted(i for b in batches for i in b)==list(range(len(metadata)))
    schedule=[]
    while len(schedule)<len(batches):
        c=[16,32,64,-1];rng.shuffle(c);schedule+=c
    blocks=[[schedule[j],[metadata[i][0] for i in b]] for j,b in enumerate(batches)]
    check=[max(range(len(batches)),key=lambda j:key([metadata[i] for i in batches[j]])) for key in (
        lambda a:max(r[1] for r in a),lambda a:max(r[2] for r in a),
        lambda a:max(r[1] for r in a)*len(a),lambda a:max(r[1] for r in a)*max(r[2] for r in a)*len(a))]
    conf=dict(source=h,n=len(blocks),preflight=check,blocks=blocks)
    with (OUT/'existing_plan.json').open('x') as f:json.dump(conf,f,separators=(',',':'))
    print(len(blocks),check,[(len(batches[j]),max(metadata[i][1] for i in batches[j])/16000) for j in check])
if __name__=='__main__':plan()
