from pathlib import Path
import json,sys,os,math,collections,hashlib,csv,random,unicodedata as U,re,platform,rapidfuzz
from itertools import zip_longest
p=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('scripts').resolve()))
from whisper_compare import compare,tokens,script,digest,lines,L
from m2_cleanup_proposal import text_norm
cache=Path('hf_access_test')
root=cache/'whisper_all'
old=root/'v2_audit'
base=cache/'finetune_v1/full.jsonl'
orig=Path('data/manifests/model2_v5_train_manual_filtered.jsonl')
scan=Path('experiments/v5/label_scan/scan.jsonl')
H=Path.home()/'Downloads/speech-ratings-short-12.json'
def obj(f):return json.loads(Path(f).read_bytes())
def sheet(f):return list(csv.DictReader(Path(f).open(encoding='utf-8-sig')))
def sha(f):
 with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def save(name,rows):
 with (p/name).open('w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,ob):(p/name).write_text(json.dumps(ob,indent=2,ensure_ascii=False),encoding='utf8')
def pct(x,y):return round(100*x/y,5) if y else 'NA'
def hr(n):return round(n/57600000,7)
assert sha(base)=='039291019807ad50e18a68ff9cabd00758e6f63a40c96c23634a252a433144d9'
assert sha(orig)==obj('reports/phase1/pcm_integrity.json')['sha256']
assert sum(obj(p/'pcm_verification.json').values())==176975
plan=obj(root/'inputs/plan.bin')
logs=''.join(f.read_text(encoding='utf8') for f in (root/'v2').glob('*.log'))
assert 'WHISPER_VERIFIED 176975' in logs
wh={};parts=[]
for j in range(57):
 f=root/f'v2/part{j:02}.jsonl';a=sha(f);n=0
 for k,h,score,prob,wlen in lines(f):
  assert k not in wh and 0<=prob<=1 and math.isfinite(score)
  wh[k]=h,score,prob,wlen,j;n+=1
 assert re.search(r'VERIFIED_PART\s+'+str(j)+r'\s+'+str(n)+r'\s+'+a,logs)
 parts.append(dict(file=f.name,count=n,sha256=a))
save('parts.csv',parts)
assert wh.keys()==plan.keys()
ctc={r['id']:r['hyp'] for r in lines(scan)}
selected={r['id'] for r in lines(old/'candidate.jsonl')}
strict={r['id'] for r in lines(old/'strict.jsonl')}
review={r['id']:r['category'] for r in lines(old/'review.jsonl')}
blocked={r['id'] for r in obj(cache/'review12_holds.json')}
nptel=obj(cache/'nptel_check/review_queue.json')
human={v['id']:v for v in obj(H).values()}
pack=json.loads((cache/'Review12.html').read_text(encoding='utf8').split('const data=')[1].split(', key=')[0])
shown={r['id']:r for r in pack}
assert shown.keys()==human.keys() and blocked=={i for i,v in human.items() if v['Transcript']=='Mismatch'}
legacy={r['clip_id']:(r['reviewer_decision'] or 'pending') for r in sheet('experiments/v5/listening_validation/review_sheet.csv')}
sample={r['recording_id']:r for r in sheet(p/'human_review_sample.csv')}
external={r['id']:r['prediction'] for r in lines(p/'hindi_predictions.jsonl')}
assert set(external)=={i for i,r in sample.items() if r['language']=='hi'} and len(external)==300
assert len(sample)==900 and not sample.keys()&human.keys()
assert all(r['reviewer_decision']=='pending' for r in sample.values())
src={r['id']:(r['raw_text'],r['text_orig'],r['text_norm'],r['language'],r['group'],r['n'],r['offset'],r['source']) for r in lines(orig)}
print('Inputs loaded',flush=True)
words='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
nums=dict(zip(words,map(str,range(21))))
def number(w):return nums.get(w,''.join(str(U.decimal(ch)) if ch.isdecimal() else ch for ch in w))
aliases='नहीं nahi nahin nhi nai|क्योंकि kyunki kyonki kyuki|क्या kya kyaa|कैसे kaise kese|है hai|हैं hain|और aur|आप aap|में mein|यह yeh yah|वह vo woh|अच्छा acha achha accha|मुझे mujhe|करना karna|तो toh|ठीक theek thik|होता hota|होती hoti|होगा hoga|लिए liye|लेकिन lekin|भी bhi|कोई koi|बहुत bahut bohot|मतलब matlab|अभी abhi|समय samay|फाइल file फ़ाइल|इमेज image|डेटा data डाटा|सिस्टम system|कंप्यूटर computer कम्प्यूटर|नंबर number नम्बर|टाइम time|क्लास class|यूज़ use यूज|प्रॉब्लम problem|कोड code|वैल्यू value|वर्ड word|फोन phone फ़ोन|लाइन line|पॉइंट point|ओके okay ok'
alias={U.normalize('NFC',w):g.split()[0] for g in aliases.split('|') for w in g.split()}
def pattern(t):return {(True,True):'mixed',(True,False):'latin',(False,True):'dev',(False,False):'other'}[script(t)]
def simple(t):return ' '.join(U.normalize('NFC',t).lower().split())
def measures(a,b):
 return (L.distance(a,b),len(a),L.distance(' '.join(a),' '.join(b)),len(' '.join(a)))
counts=collections.defaultdict(collections.Counter);examples={};reviews=[];verified=[];ext=[];groups=collections.defaultdict(set)
ids=set();classes=(p/'recording_classification.csv').open('w',encoding='utf-8-sig',newline='')
cw=csv.writer(classes);cw.writerow('recording_id source language seconds class reason old_category part whisper_hash prompt reference_script hypothesis_script flags'.split())
accepted={'strict','close_ctc'}
for r,z in zip(lines(base),lines(old/'comparisons.jsonl'),strict=True):
 i=r['id'];l=r['language'];s=r['source'];n=r['n'];k=digest(i.encode())
 assert i not in ids and i==z['id'] and src.pop(i)==tuple(r[x] for x in ['raw_text','text_orig','text_norm','language','group','n','offset','source'])
 ids.add(i);assert plan[k][1:]==[l,n]
 h,score,prob,length,j=wh.pop(k);c=ctc[i]
 assert (z['ref'],z['whisper'],z['ctc'],z['score'],z['no_speech'])==(r['text_norm'],h,c,score,prob)
 tag,e=compare(r,h,c,blocked,prob,length)
 assert tag==z['category'] and all(z[t]==[list(y) for y in e[t]] for t in ['shared','whisper_edits','ctc_edits']) and all(z[t]==e[t] for t in ['uncertain','script_difference'])
 ok=tag in accepted
 assert ok==(i in selected) and (tag=='strict')==(i in strict) and (ok or review[i]==tag)
 ref=r['text_norm'];a=tokens(ref);b=tokens(h);d=tokens(c)
 aa=' '.join(a);bb=' '.join(b);dd=' '.join(d)
 ra=pattern(aa);rb=pattern(bb)
 exact=a==b;near=L.normalized_distance(aa,dd)
 fl=dict(whisper_exact=exact,ctc_exact=a==d,selected=ok,strict=tag=='strict',shared_category=tag=='shared_disagreement',script_category=tag=='script_review',script_flag=e['script_difference'],script_inventory=ra!=rb,uncertain=e['uncertain'],empty_whisper=not b,empty_ctc=not d,empty_ref=not a,no_speech=prob>=.6,length_guard=length>=219,short_half=0<len(b)*2<len(a),relabel=r['language_orig']!=l,original_changed=r['text_orig']!=ref,norm_replay_difference=text_norm(r['text_orig'])!=ref,asr_both_differ_together=b==d and not exact,ref_mixed=ra=='mixed',ref_latin=ra=='latin',ref_dev=ra=='dev',hyp_mixed=rb=='mixed',hyp_dev=rb=='dev',hyp_latin=rb=='latin',non_nfc=U.normalize('NFC',h)!=h or U.normalize('NFC',ref)!=ref,nfc_only=simple(ref)==simple(h) and ref.lower().split()!=h.lower().split(),punct_removed=exact and simple(ref)!=simple(h),punct_context=not exact and any(U.category(ch)[0]=='P' for ch in ref+h),has_digits=any(ch.isdecimal() for ch in aa+bb),latin_variant=any(x in alias and x.isascii() for x in a+b),original_would_match=not exact and tokens(r['text_orig'])==b,ref_would_lose=exact and tokens(r['text_orig'])!=b,held=i in blocked,legacy_pending=legacy.get(i)=='pending',legacy_other=i in legacy and legacy[i]!='pending',whisper_delete=any(x[0]=='delete' for x in e['whisper_edits']),whisper_insert=any(x[0]=='insert' for x in e['whisper_edits']),whisper_replace=any(x[0]=='replace' for x in e['whisper_edits']),high_ctc_distance=tag=='whisper_only_match',exact_uncertain=exact and tag=='uncertain',exact_held=exact and tag=='human_hold',script_nonexact=not exact and e['script_difference'],same_script_nonexact=not exact and not e['script_difference'],ctc_exact_whisper_disagrees=a==d and not exact)
 fl.update(boundary_only=not exact and aa.replace(' ','')==bb.replace(' ',''),digit_only=not exact and list(map(number,a))==list(map(number,b)),spelling_only=not exact and text_norm(aa)==text_norm(bb),alias_only=not exact and [alias.get(x,x) for x in a]==[alias.get(x,x) for x in b],cross_alias=any(x!=y and x in alias and alias[x]==alias.get(y) and script(x)!=script(y) for op,_,x,y in e['whisper_edits'] if op=='replace'),punct_join_only=not exact and ''.join(x for x in simple(ref) if U.category(x)[0]!='P')==''.join(x for x in simple(h) if U.category(x)[0]!='P'))
 fl.update(otherwise_eligible=exact and near<=.20,skip_ctc_candidate=exact and not e['uncertain'] and i not in blocked,whisper_diff_near_ctc=not exact and near<=.2 and not e['uncertain'] and i not in blocked,script_near_ctc=e['script_difference'] and near<=.20 and not e['uncertain'] and i not in blocked,ref_roman_only=ra=='latin',hyp_numeric=any(ch.isdecimal() for ch in bb),flag_digit_script=e['script_difference'] and any(ch.isdecimal() for ch in bb+aa),human_without_hold=i in human and compare(r,h,c,set(),prob,length)[0] in accepted)
 flags=[x for x,y in fl.items() if y]
 if i in human:
  v=human[i];assert shown[i]['text']==ref and v['lang']==l
  cl='D' if v['Transcript']=='Mismatch' else 'A' if v['Transcript']=='Match' and v['Sound']=='Clear' and v['Noise']!='Masks words' else 'C'
  reason='listener_'+v['Transcript']+'_'+v['Sound']
  before=compare(r,h,c,set(),prob,length)[0]
  reviews.append(dict(clip=pack.index(shown[i])+1,recording_id=i,language=l,source=s,seconds=n/16000,displayed=ref,raw=r['raw_text'],whisper=h,ctc=c,listener=v['Transcript'],sound=v['Sound'],note=v['note'],category=cl,decision=tag,without_hold=before))
 elif i in nptel:cl='C';reason='prior_nptel_flag'
 elif ok:cl='B';reason=tag
 elif tag=='uncertain':cl='E';reason=tag
 else:cl='C';reason=tag
 if cl=='A':verified.append(dict(recording_id=i,source=s,language=l,seconds=n/16000,reference=ref))
 cw.writerow([i,s,l,n/16000,cl,reason,tag,j,k,'en' if l=='en' else 'hi',ra,rb,'|'.join(flags)])
 for key in ['all',l,l+'/'+s]:
  q=counts[key];q.update(flags);q['n']+=1;q['samples']+=n;q[cl]+=1;q[cl+'_samples']+=n;q['A_excluded']+=int(cl=='A' and not ok);q['D_kept']+=int(cl=='D' and ok)
  q['listener_n']+=int(i in human);q['listener_match']+=int(i in human and human[i]['Transcript']=='Match')
  q['sample_n']+=int(i in sample);q['tag_'+tag]+=1
  if i in sample:groups[key].add(r['group'])
 for flag in flags:
  if (l,flag) not in examples:examples[l,flag]=dict(language=l,flag=flag,recording_id=i,source=s,raw=r['raw_text'],text_orig=r['text_orig'],ref=ref,whisper=h,ctc=c,probability=prob,output_tokens=length,ctc_normalized_distance=near,category=tag,part=j)
 if i in external:
  x=tokens(external[i]);u=measures(a,x);v=measures(a,b)
  ext.append(dict(id=i,reference=ref,whisper=h,hindi_model=external[i],words=u[1],chars=u[3],hindi_word_edits=u[0],hindi_char_edits=u[2],whisper_word_edits=v[0],whisper_char_edits=v[2],hindi_exact=a==x,whisper_exact=a==b,weight=sample[i]['weight']))
 if len(ids)%50000==0:print(len(ids),flush=True)
classes.close()
assert len(ids)==176975 and not wh and ids==review.keys()|selected and not review.keys()&selected
assert len(ext)==300
for k,r in obj('reports/phase1/whisper_all.json')['counts'].items():
 q=counts[k];assert q['n']==r['clips'] and q['whisper_exact']==r['whisper_exact'] and q['ctc_exact']==r['ctc_exact']
 assert all(q[t]==r.get(t[4:],0) for t in q if t.startswith('tag_'))
save('example_traces.csv',list(examples.values()));save('listener_evidence.csv',sorted(reviews,key=lambda r:r['clip']));save('verified_A_only.csv',verified);save('hindi_evidence.csv',ext)
dump('metrics.json',counts)

