"""E03. Matched audio, fixed reference context. Negative deltas favor the supplied label."""
from e01_eval import *
from replay_hain import score,validation
import torch.nn.functional as F
import re
dest=root/'reports/E03'
dest.mkdir(exist_ok=True)

def script(w):
    return ('L' if re.search('[a-zA-Z]',w) else '')+('D' if re.search('[\u0900-\u097f]',w) else '')

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m,t=load('cuda')
    rows,wav,sel,test,other=panel()
    conds=['original','speech']
    banks={c:torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True) for c in conds}
    records={c:{r['i']:r for r in json.loads((out/(c+'.json')).read_text()) if r['arm']=='avg'} for c in conds}
    results=[];skipped=Counter()
    for i in test:
        ref=rows[i]['reference'].strip()
        words=ref.split()
        variants=[ref];cases=[]
        for c in conds:
            hyp=t.decode(records[c][i]['ids'])
            ops=align(words,hyp.split())
            matches={j for op,x,y,j in ops if op=='M'}
            if c=='original':clean=matches
            if hyp.split()!=words:
                cases.append(dict(c=c,kind='whole',v=len(variants)))
                variants.append(hyp)
            for op,x,y,j in ops:
                if op!='S':continue
                alt=' '.join(words[:j]+[y]+words[j+1:])
                cases.append(dict(c=c,kind='local',v=len(variants),pos=j,correct_original=j in clean,
                    script_change=script(x)!=script(y),target=x,wrong=y))
                variants.append(alt)
        if not cases:continue
        ids=[encode(t,s) for s in variants]
        if 1 in ids[0]:skipped['reference']+=1;continue
        keep=[j for j,a in enumerate(ids) if 1 not in a and len(a)]
        skipped['variant']+=len(ids)-len(keep)
        cost={}
        for c in conds:
            z=banks[c][i][0].cuda()
            enc=tail(m,m.encoder.encoders[-1],z)
            lp=m.ctc_out(enc).log_softmax(-1).transpose(0,1)
            rn={};ct={}
            for start in range(0,len(keep),4):
                k=keep[start:start+4]
                rn.update(zip(k,score(m,t,enc,[variants[j] for j in k])))
                targets=[torch.tensor(ids[j]) for j in k]
                ct.update(zip(k,F.ctc_loss(lp.repeat(1,len(k),1),torch.cat(targets).cuda(),torch.full((len(k),),len(lp)),torch.tensor(list(map(len,targets))),reduction='none').tolist()))
            cost[c]=(rn,ct)
        for d in cases:
            v=d['v']
            if v not in keep:continue
            d.update(i=i,lang=rows[i]['lang'],delta_tokens=len(ids[v])-len(ids[0]))
            for c,(rn,ct) in cost.items():
                d[c]=rn[0]-rn[v]
                diff=ct[0]-ct[v]
                d[c+'_ctc']=diff if np.isfinite(diff) else None
            results.append(d)
    (dest/'pairs.json').write_text(json.dumps(results,ensure_ascii=False),encoding='utf8')
    print(len(results),skipped,len(validation),max(validation),torch.cuda.max_memory_allocated())
if __name__=='__main__':main()
