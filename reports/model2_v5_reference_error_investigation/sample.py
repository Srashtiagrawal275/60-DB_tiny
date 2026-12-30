from analysis import *
R={r['id']:r for r in read(out/'recordings.csv') if r['policy']=='strict'}
E=[r for r in read(out/'errors.csv') if r['policy']=='strict']
for l in ['en','hi-en','hi']:
    rs=[r for r in R.values() if r['language']==l and r['source']=='Vaani']
    es=[e for e in E if e['language']==l and e['source']=='Vaani']
    print(l,collections.Counter((r['ref_script'],r['hyp_script']) for r in rs),collections.Counter(e['flag'] for e in es))
    if l=='hi-en':print(collections.Counter((e['reference'],e['prediction']) for e in es if e['flag']=='script shift').most_common(10))
cases=[]
for s,l,op,terms in [('CV28','en','D','a the are of in'),('Vaani','en','D','the a are in of'),('Vaani','en','merge',''),('Vaani','en','split',''),('Vaani','en','S','prefix'),('Vaani','hi-en','S','shift'),('Vaani','hi-en','D',''),('Vaani','hi-en','merge',''),('Vaani','hi','D','')]:
    picks=sorted([e for e in E if e['source']==s and e['language']==l and e['operation']==op and (not terms or e['reference'] in terms.split() or terms in e['flag'])],key=lambda e:float(e['seconds']))
    for e in picks:
        if e['id'] not in cases:cases.append(e['id']);break
for i,k in enumerate(cases):
    r=R[k];print(i,r['seconds'],r['reference'],'|',r['hypothesis'])
print('cv',[(r['term'],r['reference_n'],r['D']) for r in read(out/'english.csv') if r['source']=='CV28' and r['policy']=='strict' and r['term'].startswith('class')])
print('frames', [sum(int(r[k]) for r in read(out/'frame_summary.csv')) for k in ['high_energy','high_blank_only']])
write('sample.csv',[R[k] for k in cases])
