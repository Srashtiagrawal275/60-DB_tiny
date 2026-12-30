from analysis import *
R={r['id']:r for r in read(out/'recordings.csv') if r['policy']=='strict'}
E=[r for r in read(out/'errors.csv') if r['policy']=='strict']
ids=list(dict.fromkeys(r['id'] for r in E if r['source']=='CV28' and r['operation']=='D'))
for i,k in enumerate(ids):
    r=R[k]
    print(i,r['reference'],'|',','.join(e['reference'] for e in E if e['id']==k and e['operation']=='D'),'|',r['hypothesis'])
write('cv_deletion_cases.csv',[R[k] for k in ids])
