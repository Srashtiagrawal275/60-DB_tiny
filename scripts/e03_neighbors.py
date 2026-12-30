"""Check the local result using decoded neighbors instead of supplied neighbors."""
from e03_pairs import *
@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    m,t=load('cuda')
    rows,wav,sel,test,other=panel()
    summary=[]
    for c in ['original','speech']:
        bank=torch.load(out/(c+'.cache'),map_location='cpu',weights_only=True)
        rs={r['i']:r for r in json.loads((out/(c+'.json')).read_text()) if r['arm']=='avg'}
        for i in test:
            ref=rows[i]['reference'].split()
            h=t.decode(rs[i]['ids']).split()
            j=0;variants=[' '.join(h)];positions=[]
            for op,x,y,pos in align(ref,h):
                if op=='S':
                    assert h[j]==y
                    variants.append(' '.join(h[:j]+[x]+h[j+1:]))
                    positions.append(pos)
                if op!='D':j+=1
            if not positions:continue
            seqs=[encode(t,s) for s in variants]
            assert all(1 not in seq for seq in seqs)
            enc=tail(m,m.encoder.encoders[-1],bank[i][0].cuda())
            costs=[]
            for a in range(0,len(variants),4):costs.extend(score(m,t,enc,variants[a:a+4]))
            for k,pos in enumerate(positions,1):
                summary.append(dict(c=c,i=i,pos=pos,delta=costs[k]-costs[0],equal=len(seqs[k])==len(seqs[0])))
    (dest/'decoded_neighbors.json').write_text(json.dumps(summary))
    pairs={(r['c'],r['i'],r['pos']):r for r in json.loads((dest/'pairs.json').read_text(encoding='utf8')) if r['kind']=='local'}
    for c in ['original','speech']:
        a=[r for r in summary if r['c']==c]
        print(c,len(a),sum(r['delta']>0 for r in a),sum(r['delta']>0 and pairs[c,r['i'],r['pos']][c]>0 for r in a))
if __name__=='__main__':check()
