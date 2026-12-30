import csv,json
from pathlib import Path
from collections import Counter,defaultdict
from audit_v5_languages import align
base=Path('reports')
result=defaultdict(lambda:defaultdict(Counter))
with (base/'model2_v5_streaming_parity/final_comparison.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        ref=r['reference'].strip()
        for tag in ['stream_before','stream_after','offline']:
            hyp=r[tag].strip()
            ops=align(ref.split(),hyp.split())
            a=result[r['lang']][tag]
            a.update(clips=1,words=len(ref.split()),chars=len(ref),edits=sum(o!='M' for o,*_ in ops),
                     char_errors=sum(o!='M' for o,*_ in align(ref,hyp)),
                     final_exact=int(hyp.split()[-1:]==ref.split()[-1:]),
                     final_deleted=sum(o=='D' and k==len(ref.split())-1 for o,_,_,k in ops),
                     equals_offline=int(hyp==r['offline'].strip()))
for lang,group in result.items():
    for tag,d in group.items():
        assert d['clips']==100
        d.update(WER=round(100*d['edits']/d['words'],2),CER=round(100*d['char_errors']/d['chars'],2))
        print(lang,tag,d['WER'],d['CER'],d['final_exact'],d['final_deleted'],d['equals_offline'])
(base/'phase1/stream_final.json').write_text(json.dumps(result,indent=2))
