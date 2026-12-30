from score import *
import itertools
def fields(r,m):
    a=r['norm_ref'].split();b=r['results'][m]['norm_hyp'].split()
    ops=align(a,b)
    v=Counter();v['words']=len(a);v['n']=1
    v['only_boundary']=int(a!=b and ''.join(a)==''.join(b))
    v['mixed']=int(script(' '.join(b))=='LD')
    v['exact']=int(a==b)
    v['empty']=int(not b)
    v['repeated_pairs']=sum((Counter(i for i,j in zip(b,b[1:]) if i==j)-Counter(i for i,j in zip(a,a[1:]) if i==j)).values())
    v['unreferenced_insertions']=sum(k=='I' and y not in a for k,x,y,j in ops)
    hits=set()
    for k,x,y,j in ops:
        v[k]+=1
        if k=='M':hits.add(j)
        if k=='I':continue
        if len(x)<=3:v['short_words']+=1;v['short_deleted']+=k=='D'
        if k=='S' and (script(x),script(y)) in [('D','L'),('L','D')]:v['script_swap']+=1
        if script(x)=='L':v['latin']+=1;v['latin_ok']+=k=='M'
        if script(x)=='D':v['deva']+=1;v['deva_ok']+=k=='M'
        if any(0<=i<len(a) and {script(x),script(a[i])}=={'L','D'} for i in [j-1,j+1]):
            v['switch_adjacent']+=1;v['switch_correct']+=k=='M'
    return v,hits
def main():
    s=[r for r in rows('recording_predictions') if r['study']=='main']
    table=[];pairs=[];wordrows=[];examples=[]
    def val(r,m):return r['results'][m]['normalized']
    def cat(r,m):
        ok1=val(r,'beam')['exact'];ok2=val(r,m)['exact']
        return ('D' if ok2 else 'B') if ok1 else ('A' if ok2 else 'C')
    for r in s:
        for m in ['live','file']:
            pairs.append(dict(uid=r['uid'],id=r['id'],lang=r['lang'],condition=r['condition'],group=r['group'],source=r['source'],mode=m,category=cat(r,m),beam_we=val(r,'beam')['WE'],tiny_we=val(r,m)['WE'],raw_ref=r['ref'],v5=r['results']['beam']['hyp'],tiny=r['results'][m]['hyp']))
    write('categories.csv',pairs)
    for r in s:
        for m in modes[:-1]:
            v,h=fields(r,m);r[m]=v;r[m+'_hits']=h
    col='n words M S D I exact short_words short_deleted script_swap only_boundary mixed empty repeated_pairs unreferenced_insertions latin latin_ok deva deva_ok switch_adjacent switch_correct'.split()
    for (l,c,k,z),rs in split_rows(s).items():
        if l=='supported_pool':continue
        for m in modes[:-1]:
            t=sum((r[m] for r in rs),Counter())
            table.append(dict(lang=l,condition=c,axis=k,level=z,mode=m,**{k:t[k] for k in col}))
    write('patterns.csv',table)
    grouped=[]
    for l in ['en','hi','hi-en']:
        part=[r for r in s if r['lang']==l]
        for g in sorted({r['group'] for r in part}):
            a=[r for r in part if r['group']==g]
            grouped.append(dict(lang=l,group=g,id=a[0]['id'],source=a[0]['source'],**{m:sum(val(r,m)['WE'] for r in a) for m in modes[:-1]}))
        for c in ['original','cafe','speech','all_views']:
            a=[r for r in part if r['condition']==c or c=='all_views']
            for m in ['live','file']:
                by=defaultdict(lambda:defaultdict(set))
                for r in a:
                    for j,w in enumerate(r['norm_ref'].split()):
                        b=j in r['beam_hits'];t=j in r[m+'_hits']
                        key='tiny' if t and not b else 'v5' if b and not t else 'both' if b else 'neither'
                        by[w][key].add(r['id'])
                for w,b in by.items():
                    wordrows.append(dict(lang=l,condition=c,mode=m,word=w,**{k:len(b[k]) for k in ['tiny','v5','both','neither']},tiny_ids=' | '.join(sorted(b['tiny'])),v5_ids=' | '.join(sorted(b['v5']))))
    write('word_contrasts.csv',wordrows);write('group_errors.csv',grouped)
    lines=['# Error analysis','',
      'Primary comparison uses V5 beam and TinyASR session-final after common normalization. Counts are per waveform. The same 36 groups per language recur across conditions. Mixed-language rows are exploratory. Exact-match categories A/B/C/D mean only Tiny correct, only V5 correct, neither exact, both exact. Raw and normalized metrics remain available separately.','',
      '| Label | Condition | A | B | C | D | V5 lower edits | Tiny lower edits | Tied |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for l in ['en','hi','hi-en']:
        for c in ['original','cafe','speech']:
            a=[r for r in pairs if r['lang']==l and r['condition']==c and r['mode']=='live']
            v=Counter(r['category'] for r in a)
            x=sum(r['beam_we']<r['tiny_we'] for r in a);y=sum(r['beam_we']>r['tiny_we'] for r in a)
            lines.append(f'| {l} | {c} | {v["A"]} | {v["B"]} | {v["C"]} | {v["D"]} | {x} | {y} | {len(a)-x-y} |')
    lines+=['','## Patterns across the whole panel','','Entries are V5 beam / Tiny session-final. Short means at most three Unicode codepoints. A script swap is a Latin-only versus Devanagari-only substitution. Boundary-only means identical after deleting spaces. Repetitions count excess adjacent identical pairs. Insertions absent from the reference can reflect background speech or annotation mismatch and are not proof of hallucination.','','| Language | Short deletions | Script swaps | Boundary-only clips | Excess repeats | Novel insertions | Empty outputs |','|---|---|---|---|---|---|---|']
    for l in ['en','hi','hi-en']:
        a=[r for r in table if r['lang']==l and r['condition']=='all_views' and r['axis']=='all' and r['mode'] in ['beam','live']]
        lines.append('| '+l+' | '+' | '.join(' / '.join(str(r[k]) for r in a) for k in ['short_deleted','script_swap','only_boundary','repeated_pairs','unreferenced_insertions','empty'])+' |')
    lines+=['','## Recurrent contrasts','','Counts are distinct foreground IDs where one model aligned the word correctly and the other missed it, across the three versions. At least two IDs and more wins than reverse wins required. Same clip may contribute to both directions. See word_contrasts.csv for full IDs.']
    for l in ['en','hi','hi-en']:
        for side,other in [('tiny','v5'),('v5','tiny')]:
            a=[r for r in wordrows if r['condition']=='all_views' and r['lang']==l and r['mode']=='live' and r[side]>=2 and r[side]>r[other]]
            a.sort(key=lambda r:(r[other]-r[side],-r[side],r['word']))
            lines+=['',l+' '+side+' advantages (wins/reverse) — '+(', '.join(f"{r['word']} ({r[side]}/{r[other]})" for r in a[:10]) or 'none meeting threshold')]
    lines+=['','## Matched recording examples','','Selected mechanically by largest absolute difference in word edits per category and language, then UID. C ties favor larger common errors. Examples illustrate patterns, not prevalence.']
    for l in ['en','hi','hi-en']:
        for k in 'ABC':
            a=[r for r in pairs if r['lang']==l and r['mode']=='live' and r['category']==k]
            if not a:continue
            r=min(a,key=lambda r:(-abs(r['beam_we']-r['tiny_we']),-r['tiny_we'],r['uid']))
            lines+=['',f"### {l} · {k} · {r['uid']}",'',f"Recording `{r['id']}`",'','- Reference — '+r['raw_ref'],'- V5 — '+r['v5'],'- Tiny — '+r['tiny']]
    lines+=['','## Targeted signals','','First UID with each flag per system. Each example includes the supplied text and both outputs. Counts by slice appear in patterns.csv.']
    for name in ['script_swap','short_deleted','only_boundary','repeated_pairs','unreferenced_insertions']:
        for m in ['beam','live']:
            r=next((r for r in s if r[m][name]),None)
            if r:lines+=['',f"**{name} · {m}** · {r['uid']} · `{r['id']}`",'','- Reference — '+r['ref'],'- V5 — '+r['results']['beam']['hyp'],'- Tiny — '+r['results']['live']['hyp']]
    (D/'error_analysis.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':main()
