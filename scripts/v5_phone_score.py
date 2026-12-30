"""Score reviewed local phone trials. No recording, network or model inference."""
import argparse,csv,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import edit_distance

def score(inputs):
    seen=set()
    groups=defaultdict(list)
    for path in inputs:
        with path.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if not any(r[k].strip() for k in ['consent','seconds','hypothesis','verified_reference']):continue
                if r['consent'].strip().lower()!='yes':raise ValueError('Check consent before scoring')
                key=tuple(r[k].strip() for k in ('speaker_code','device_class','build','microphone','actual_processing','trial'))
                if not all(key) or key in seen:raise ValueError('Missing metadata or repeated trial')
                seen.add(key)
                duration=float(r['seconds'])
                if not 0<duration<=60.5:raise ValueError('Invalid duration')
                silence=r['task']=='no_foreground_speech_30s'
                ref=r['verified_reference'].strip()
                hyp=r['hypothesis'].strip()
                if not hyp:raise ValueError('Set an empty recognition to [empty] explicitly')
                if hyp=='[empty]':hyp=''
                if bool(ref)==silence:raise ValueError('Provide a checked reference for speech only')
                group=(r['build'],r['device_class'],r['condition'],r['language'],r['rate'],r['mode'],r['actual_processing'],r['task'])
                groups[group].append((ref,hyp,duration))
    if not groups:raise ValueError('No reviewed trials')
    for group,rows in sorted(groups.items()):
        seconds=sum(x[2] for x in rows)
        words=sum(len(a.split()) for a,b,d in rows)
        chars=sum(len(a) for a,b,d in rows)
        if words:
            wer=100*sum(edit_distance(a.split(),b.split()) for a,b,d in rows)/words
            cer=100*sum(edit_distance(a,b) for a,b,d in rows)/chars
            metrics=[round(wer,2),round(cer,2),'']
        else:
            metrics=['','',round(60*sum(len(b.split()) for a,b,d in rows)/seconds,2)]
        yield [*group,len(rows),words,chars,round(seconds,2),*metrics]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('inputs',nargs='+',type=Path)
    args=parser.parse_args()
    result=list(score(args.inputs))
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('build device condition language rate requested actual task clips words chars seconds WER CER background_words_per_min'.split())
    writer.writerows(result)
