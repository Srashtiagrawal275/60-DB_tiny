from train import *
import collections
from e03_holdout import base
def inspect():
    path=ROOT/'data/manifests/model2_v5_train_manual_filtered.jsonl'
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha=='0e69bbb1b1a33d3919899ecb3abf6ff0d673a2522b0c7b5bfc92d10b9255e520'
    hold=records('reserved')+list(map(json.loads,(ROOT/'experiments/v5/v5_dev_vaani.jsonl').read_bytes().splitlines()))
    groups={r['group'] for r in hold}
    ids={r['id'] for r in hold}
    dur=[];sources={};lang=collections.Counter();txt=[];over=collections.Counter()
    with path.open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            assert r['text']==r['text_orig']
            over['id']+=r['id'] in ids;over['group']+=r['group'] in groups
            dur.append(r['n']/16000);txt.append(len(r['text_orig']))
            lang[r['language']]+=1
            k=r['pcm_set'];sources[k]=max(sources.get(k,0),r['offset']+r['n'])
    assert all((base/(k+'.pcm')).stat().st_size>=2*n for k,n in sources.items())
    result=dict(sha=sha,lang=lang,overlap=over,hours=sum(dur)/3600,durations=np.percentile(dur,[0,50,95,99,100]).tolist(),max_chars=max(txt),packs=len(sources),gt7=sum(x>7 for x in dur))
    print(result)
    (OUT/'corpus.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':inspect()
