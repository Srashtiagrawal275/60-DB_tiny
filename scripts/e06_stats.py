from e06_diag import *
from collections import defaultdict
import unicodedata
def main():
 scores={(r['pair'],r['part']):r for i in range(4) for r in read(d/f'scores{i}.jsonl')}
 assert len(scores)==522
 gs=list(read(d/'gain.jsonl'))
 for z in gs:
    r=scores[z['pair'],z['part']]
    r.update(z)
 rows=[]
 for r in scores.values():
    ref=r['ref'].split()
    a=dict(pair=r['pair'],part=r['part'],lang=r['lang'],words=len(ref),oracle=r['oracle'],chars=len(r['ref']),sec=r['sec'],wps=r['wps'],T=r['T'],U=r['U'],invalid=int(r['need']>r['T']),unk=r['unk'],cap=r['em'].count(5),multi=sum(k>1 for k in r['em']),emitted=sum(r['em']),rms=r['rms'],clip=int(r['rail']>.001))
    for k,s in r['pred'].items():
        a[k]=edit_distance(ref,s.split())
        if k=='beam':
            a['ce']=edit_distance(r['ref'],s)
            ops=Counter(op for op,*_ in align(ref,s.split()))
            for op in 'SDI':a[op]=ops[op]
            a['nfc']=edit_distance(unicodedata.normalize('NFC',r['ref']).split(),unicodedata.normalize('NFC',s).split())
    if len(gs)==522:
        for k,s in zip(['base','low','adj','recover'],r['preds']):a[k]=edit_distance(ref,s.split())
        a['rn']=r['rn'];a['ct']=r['ct']
    rows.append(a)
 with (d/'metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 rng=np.random.default_rng(606)
 keys='ctc greedy beam oracle full nfc S D I'.split()
 if len(gs)==522:keys+='base low adj recover'.split()
 print('lang split n',*keys,'CER TPS FPS tok/frame invalid cap unk multi% mean RMS clip rn ct')
 for lang in ['all']+langs:
    parts={}
    for split in ['train','dev','test']:
        rs=sorted([r for r in rows if (lang=='all' or lang==r['lang']) and r['part']==split],key=lambda r:r['pair'])
        parts[split]=rs
        def tot(k):return sum(r[k] for r in rs)
        print(lang,split,len(rs),*[round(100*tot(k)/tot('words'),2) for k in keys],round(100*tot('ce')/tot('chars'),2),*[round(tot(k)/tot('sec'),2) for k in ['U','T']],round(tot('U')/tot('T'),3),tot('invalid'),tot('cap'),tot('unk'),round(100*tot('multi')/tot('T'),2),round(tot('rms')/len(rs),3),tot('clip'),*[round(np.mean([r[k] for r in rs if r[k]!=None]),3) for k in ['rn','ct'] if k in rs[0]])
    ix=rng.integers(len(rs),size=(5000,len(rs)))
    def boot(s,k):
        b=parts[s]
        return 100*np.array([r[k] for r in b])[ix].sum(1)/np.array([r['words'] for r in b])[ix].sum(1)
    for k,s,j in [('beam','train','beam'),('full','test','greedy'),('beam','test','greedy'),('adj','test','base'),('low','test','base'),('recover','test','low')]:
        if k in keys:print(k,'minus',s,j,np.round(np.percentile(boot('test',k)-boot(s,j),[2.5,97.5]),2))
 for fast in (False,True):
    rs=[r for r in rows if (r['wps']>=3.5)==fast]
    print('fast',fast,len(rs),tot('U')/tot('T'),tot('emitted')/tot('T'),tot('multi')/tot('T'),tot('invalid'),tot('cap'))
 print('gain rows',len(gs))
if __name__=='__main__':main()
