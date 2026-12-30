"""Approved U+0931 token-boundary adapter. Never rewrites stored text."""
import unicodedata as ud
from src.evaluation.metrics import cer,wer

def encode(tok,s):
    return tok.encode(s.replace('\u0931','\u0930\u093c'))

def canonical(s):
    return ud.normalize('NFC',s)

def decode(tok,ids):
    return canonical(tok.decode(ids))

def score(rows):
    result={}
    for mode,fn in [('strict',str),('unicode_nfc',canonical)]:
        refs=[fn(d['ref']) for d in rows]
        hyps=[fn(d['hyp']) for d in rows]
        result[mode]=dict(cer=100*cer(refs,hyps),wer=100*wer(refs,hyps))
    return dict(clips=len(rows),**result)

def metrics(val,india):
    groups={'Hindi':[r for r in val if r['lang']=='hi'],'Hinglish':[r for r in val if r['lang']=='hi-en'],'Indian English':india}
    groups['Target pooled']=sum(groups.values(),[])
    groups['v1_val']=val
    groups['Both fixed sets']=val+india
    groups['Peoples Speech']=[r for r in val if r['lang']=='en']
    return {k:score(v) for k,v in groups.items()}
