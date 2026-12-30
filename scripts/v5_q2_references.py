"""Read-only canonical representation and strict scoring diagnostics."""
import csv,json,unicodedata as ud
from collections import Counter
from scripts.v5_r1_data import R,PD,TOKEN,Tokenizer,rows,text_norm,cer,wer
tok=Tokenizer.load(TOKEN)
ch=chr(0x931);pair=ud.normalize('NFD',ch)
assert tok.encode(pair)==[80,87] and ud.normalize('NFC',pair)==ch
data=json.loads((R/'v5_readiness_val.json').read_text())
source={r['id']:r for r in rows(PD/'v1_val.jsonl')}
assert len(data)==len(source)==len({d['id'] for d in data})==1924
ids={r['id'] for r in csv.DictReader(open(R/'v5_r1_validation_oov.csv',encoding='utf8'))}
details=[]
for d in data:
    ref=d['ref'];assert ref==source[d['id']]['text']
    if ch in ref:
        details.append([d['id'],next(w for w in ref.split() if ch in w),tok.encode(ch),tok.encode(pair)])
    for x in [ref,text_norm(ref)]:
        repr_x=x.replace(ch,pair)
        assert tok.decode(tok.encode(repr_x))==repr_x and ud.normalize('NFC',repr_x)==ud.normalize('NFC',x)
assert {d[0] for d in details}==ids and len(ids)==14
with (R/'v5_q2_reference_ids.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['id','affected_word','strict_token_ids','equivalent_token_ids']);w.writerows(sorted(details))
scores={}
for name,sub in [('v1_val',data),('hi-en',[d for d in data if d['lang']=='hi-en']),('affected',[d for d in data if d['id'] in ids])]:
    scores[name]={}
    for mode in ['strict','representable_subset','pair_reference','canonical_roundtrip','approved_norm_pair']:
        use=[d for d in sub if mode!='representable_subset' or d['id'] not in ids]
        if not use:continue
        refs=[];hyps=[]
        for d in use:
            x=d['ref']
            if mode=='approved_norm_pair':x=text_norm(x)
            if mode in ('pair_reference','canonical_roundtrip','approved_norm_pair'):x=x.replace(ch,pair)
            if mode=='canonical_roundtrip':x=ud.normalize('NFC',tok.decode(tok.encode(x)))
            refs.append(x);hyps.append(d['hyp'])
        scores[name][mode]=[len(use),round(cer(refs,hyps)*100,5),round(wer(refs,hyps)*100,5)]
print(scores)
(R/'v5_q2_reference_scores.json').write_text(json.dumps(scores,indent=2))
