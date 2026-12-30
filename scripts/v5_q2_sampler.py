"""Check the proposal for one complete epoch without loading any audio or training."""
from src.data.packed import duration_batches
from scripts.v5_r1_data import TRAIN,rows,R
import hashlib,json
class Index:
    def __init__(self):
        self.items=[{'n':d['n'],'id':d['id']} for d in rows(TRAIN)]
    def __len__(self):return len(self.items)
    def seconds(self,i):return self.items[i]['n']/16000
if __name__=='__main__':
    ds=Index()
    plan=duration_batches(ds,72,True,36200)
    ids=[d['id'] for d in ds.items]
    assert len(set(ids))==len(ids)==181520
    ranks=[{ids[i] for b in plan[r::2] for i in b} for r in [0,1]]
    assert not ranks[0]&ranks[1] and ranks[0]|ranks[1]==set(ids)
    assert sum(map(len,plan))==len(ids)
    assert max(len(b)*max(ds.seconds(i) for i in b) for b in plan)<=72
    info=dict(clips=len(ids),microbatches=len(plan),full_groups=len(plan)//4,carry=len(plan)%4,
              rank_counts=list(map(len,ranks)),overlap=0,missing=0,
              plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest())
    print(info)
    (R/'v5_q2_sampler.json').write_text(json.dumps(info,indent=2))

