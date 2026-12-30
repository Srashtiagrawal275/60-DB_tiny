from score import *
def audit():
    data=rows('recording_predictions')
    t=[]
    for r in data:
        for m in modes[:-1]:
            v=r['results'][m]
            t.append(dict(uid=r['uid'],id=r['id'],source=r['source'],lang=r['lang'],condition=r['condition'],mode=m,reference_script=script(r['norm_ref']),output_script=script(v['norm_hyp']),deva_words=sum('D' in script(x) for x in v['norm_hyp'].split()),latin_words=sum('L' in script(x) for x in v['norm_hyp'].split()),errors=v['normalized']['WE']))
    write('script_check.csv',t)
    for l in ['en','hi','hi-en']:
        for c in ['original','cafe','speech','en_speech']:
            for m in ['beam','live']:
                a=[r for r in t if r['lang']==l and r['condition']==c and r['mode']==m]
                if a:print(l,c,m,dict(Counter(x['output_script'] for x in a)),sum(x['deva_words'] for x in a))
if __name__=='__main__':audit()
