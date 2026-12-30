import json,collections as c
read=lambda p:map(json.loads,open(p,encoding='utf8'))
tr={};gs=set();hist=c.defaultdict(c.Counter)
import re
for r in read('data/manifests/model2_v5_train_manual_filtered.jsonl'):
 l=r['language'];s=r['text'];a=hist[l];gs.add(r['group']);tr[r['source'],s]=r
 a['n']+=1;a['short2']+=r['n']<32000;a['no_raw']+=not r.get('raw_text');a['diff']+=s!=r['text_orig'];a['both']+=int(bool(re.search('[a-z]',s) and re.search('[\u0900-\u097f]',s)))
print(hist)
pairs=[]
for k in ('v3_eval_nisp','v1_cv27_india_dev','v1_test_kathbath','v1_test_mucs','v1_cv27_hi_test','v3_eval_vaani'):
 a=c.Counter()
 for x in read('D:/STT-60db-data/packed/'+k+'.jsonl'):
    if x['group'] in gs:continue
    y=tr.get((x['source'],x['text']))
    if y and y['id']!=x['id']:
        a[x['source']]+=1;pairs.append([y,dict(x,pcm_set=x.get('pcm_set',k))])
 print(k,a)
json.dump(pairs,open('reports/E06/identical.json','w'))
